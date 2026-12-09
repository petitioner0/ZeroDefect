"""Check expert-specific GAE and actual PPO updates on all three policies."""
from copy import deepcopy
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import EntityVocabulary, Obs, VecEnv
from sts2env.protocol import HEADER_INTS
from sts2rl.combat_sil import CombatReplayBuffer, CombatSILConfig, sil_losses, update_combat_sil
from sts2rl.decision_router import ModelRole
from sts2rl.entity_models import CombatModel, EntityModelConfig, ResourceModel
from sts2rl.group_rollout import GroupRollout, GroupRolloutCollector
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel
from sts2rl.routed_rollout import EMPTY_PATH, EpisodeTrajectory, PolicyVersions, RolloutBatch, RolloutStep, StepType, _Episode
from sts2rl.routed_trainer import PPOConfig, PPOStats, RoutedPPOConfig, RoutedPPOTrainer, decision_gae
from sts2rl.terminal_reward import GameResult, terminal_rewards


def timeline_observation(step: int, done: bool = False, *, in_combat: bool = False, combats_won: int = 0,
                         act: int = 0) -> Obs:
    header = np.zeros(HEADER_INTS, np.int32)
    header[4:6] = done
    header[6] = act
    header[11:13] = in_combat, combats_won
    header[13] = step
    empty = np.empty((0, 0))
    return Obs(header, empty, empty, empty, empty, empty)


def gae_step(time: int, role: ModelRole, value: float, *, gamma: float = 1., gae_lambda: float = 1., **fields) -> RolloutStep:
    return RolloutStep(timeline_observation(time), EMPTY_PATH, (True,), 0, 0., value, role, "episode",
                       time, time, 1, gamma=gamma, gae_lambda=gae_lambda, **fields)


class DecisionGAETest(unittest.TestCase):
    def test_counts_act2_wins_by_the_act_where_the_battle_ended(self) -> None:
        episode = _Episode(torch.Generator())
        states = (
            timeline_observation(0, in_combat=True, combats_won=8),
            timeline_observation(1, act=1, in_combat=True, combats_won=9),
            timeline_observation(2, act=1, in_combat=True, combats_won=9),
            timeline_observation(3, act=1, in_combat=True, combats_won=10),
            timeline_observation(4, act=2, in_combat=True, combats_won=11),
            timeline_observation(5, act=2, combats_won=12),
        )
        for index, (before, after) in enumerate(zip(states, states[1:])):
            episode.pending = replace(gae_step(index, ModelRole.COMBAT, 0.), observation=before)
            episode.receive(after)
        self.assertEqual(episode.finish("game_over").act2_combat_wins, 2)

    def test_records_battle_boundary_from_engine_state(self) -> None:
        combat = ModelRole.COMBAT
        collector_episode = _Episode(torch.Generator())
        states = (
            timeline_observation(0, in_combat=True, combats_won=8),
            timeline_observation(1, in_combat=True, combats_won=8),
            timeline_observation(2, in_combat=True, combats_won=9),
            timeline_observation(3, combats_won=9),
        )
        for index, (before, after) in enumerate(zip(states, states[1:])):
            collector_episode.pending = replace(gae_step(index, combat, 0.), observation=before)
            collector_episode.receive(after)
        self.assertEqual([step.battle_ended for step in collector_episode.steps], [False, True, True])

    def test_combat_bootstraps_at_each_battle_exit(self) -> None:
        combat, resource, _ = ModelRole
        steps = (
            gae_step(0, combat, .125),
            gae_step(1, combat, .25, battle_ended=True),
            gae_step(2, resource, .75),
            gae_step(3, combat, .5, battle_ended=True),
            gae_step(4, combat, -.25),
            gae_step(5, combat, .5, reward=-1., terminated=True, battle_ended=True),
        )
        episode = EpisodeTrajectory("episode", steps, timeline_observation(6, done=True), "game_over")
        first, second, last = decision_gae(episode)[combat]
        self.assertEqual([chain.steps for chain in (first, second, last)], [steps[:2], steps[3:4], steps[4:]])
        np.testing.assert_array_equal(first.advantages, (.625, .5))
        np.testing.assert_array_equal(first.returns, (.75, .75))
        np.testing.assert_array_equal(second.returns, (-.25,))
        np.testing.assert_array_equal(last.returns, (-1., -1.))

    def test_resource_folds_rewards_and_discounts_at_environment_rate(self) -> None:
        combat, resource, map_role = ModelRole
        steps = (
            gae_step(0, resource, 1., reward=1., gamma=.5, gae_lambda=.5),
            gae_step(1, combat, 99., reward=2., gamma=.25, gae_lambda=0., battle_ended=True),
            gae_step(2, map_role, 100., step_type=StepType.VIRTUAL, gae_lambda=0.),
            gae_step(2, map_role, 99., reward=4., gamma=.5, gae_lambda=0.),
            gae_step(3, resource, 2., reward=3., gamma=.5),
            gae_step(4, combat, 99., reward=8., gamma=.25, terminated=True, battle_ended=True),
        )
        episode = EpisodeTrajectory("episode", steps, timeline_observation(5, done=True), "game_over")
        chain, = decision_gae(episode)[resource]
        self.assertEqual(chain.steps, (steps[0], steps[4]))
        np.testing.assert_array_equal(chain.rewards, (2.5, 7.))
        np.testing.assert_array_equal(chain.returns, (2.78125, 7.))
        undiscounted = replace(episode, steps=tuple(replace(step, gamma=1., gae_lambda=1.) for step in steps))
        chain, = decision_gae(undiscounted)[resource]
        np.testing.assert_array_equal(chain.rewards, (7., 11.))
        np.testing.assert_array_equal(chain.returns, (18., 11.))

    def test_map_keeps_virtual_steps_and_execution_in_the_same_chain(self) -> None:
        combat, resource, map_role = ModelRole
        steps = (
            gae_step(0, map_role, .25, gae_lambda=.5, step_type=StepType.VIRTUAL),
            gae_step(0, map_role, .5, gae_lambda=.5, step_type=StepType.VIRTUAL),
            gae_step(0, map_role, 1., gamma=.5, gae_lambda=.75),
            gae_step(1, combat, 50., gamma=.5, reward=2., battle_ended=True),
            gae_step(2, resource, 60., gamma=.5, reward=4.),
            gae_step(3, map_role, 2., gae_lambda=.5, step_type=StepType.VIRTUAL),
            gae_step(3, map_role, 3., gamma=.5, gae_lambda=.75),
            gae_step(4, resource, 70., reward=8., terminated=True),
        )
        episode = EpisodeTrajectory("episode", steps, timeline_observation(5, done=True), "game_over")
        chain, = decision_gae(episode)[map_role]
        self.assertEqual(chain.steps, (*steps[:3], *steps[5:7]))
        np.testing.assert_array_equal(chain.rewards, (0., 0., 2., 0., 4.))
        np.testing.assert_array_equal(chain.returns, (1.09765625, 1.6953125, 2.390625, 3.5, 4.))


class CombatSILTest(unittest.TestCase):
    def test_clears_sil_at_the_first_round_crossing_a_million_interactions(self) -> None:
        torch.set_num_threads(1)
        vocab_file = Path(__file__).resolve().parents[1] / "engine" / "catalog" / "vocab.txt"
        vocab = EntityVocabulary(tuple(vocab_file.read_text(encoding="utf-8").splitlines()), {})
        cfg = EntityModelConfig(len(vocab), 16, 1, 4, 32, True, 0., 16, 16, 32)
        map_cfg = MapPolicyConfig(state_hidden_size=16, state_layers=1, state_ffn_dimension=32,
                                  path_hidden_size=16, path_layers=1, path_ffn_dimension=32,
                                  gnn_hidden_size=8, policy_hidden_size=16, critic_hidden_size=16)
        trainer = RoutedPPOTrainer(CombatModel(cfg), ResourceModel(cfg), MapPolicyModel(vocab, map_cfg),
                                   frozen_roles=frozenset((ModelRole.RESOURCE, ModelRole.MAP)))
        legacy = trainer.state_dict()
        del legacy["ppo_config"]["sil"]["reset_interval_steps"]
        legacy["environment_interactions"] = 999_997
        trainer.load_state_dict(legacy)

        def train_round():
            versions = trainer.policies.versions
            rewards = terminal_rewards([GameResult(5, False), GameResult(7, False)], versions)
            episodes = []
            for index, reward in enumerate(rewards):
                step = replace(gae_step(0, ModelRole.COMBAT, 0., reward=reward.final_reward,
                                        terminated=True, battle_ended=True),
                               episode_id=str(index), policy_version=versions.combat)
                episodes.append(EpisodeTrajectory(str(index), (step,), timeline_observation(1, done=True),
                                                  "game_over", terminal_reward=reward))
            trainer.update((GroupRollout("group", "SEED", (1, 2), RolloutBatch(versions, tuple(episodes))),))

        with patch.object(trainer, "_update_model", return_value=PPOStats(samples=2, updates=1)):
            train_round()
            self.assertEqual((trainer.environment_interactions, trainer.sil_stats.buffer_size), (999_999, 2))
            self.assertEqual(trainer.state_dict()["sil_credit"], .25)
            train_round()
            self.assertEqual((trainer.environment_interactions, trainer.sil_stats.buffer_size), (1_000_001, 0))
            self.assertEqual(trainer.sil_stats.reset_at_training_steps, 1_000_000)
            self.assertEqual(trainer.state_dict()["sil_credit"], 0.)
            self.assertEqual(trainer.state_dict()["optimizer_steps"]["combat"], 2)
            train_round()
            self.assertEqual((trainer.environment_interactions, trainer.sil_stats.buffer_size), (1_000_003, 2))
            self.assertIsNone(trainer.sil_stats.reset_at_training_steps)

    def test_positive_error_and_detached_policy_weight(self) -> None:
        log_prob = torch.tensor([-1., -2., -3.], requires_grad=True)
        value = torch.tensor([.25, .5, .75], requires_grad=True)
        returns = torch.tensor([1., .5, .25])
        policy_loss, value_loss, active = sil_losses(log_prob, value, returns)
        torch.testing.assert_close(policy_loss, torch.tensor(.25))
        torch.testing.assert_close(value_loss, torch.tensor(.09375))
        self.assertEqual(active.tolist(), [True, False, False])
        policy_loss.backward()
        self.assertIsNone(value.grad)
        torch.testing.assert_close(log_prob.grad, torch.tensor([-.25, 0., 0.]))
        value_loss.backward()
        torch.testing.assert_close(value.grad, torch.tensor([-.25, 0., 0.]))

    def test_replay_keeps_original_outcomes_and_expires_old_decisions(self) -> None:
        versions = PolicyVersions(1, 2, 3)
        outcomes = (GameResult(5, False), GameResult(50, True), GameResult(5, False))
        reward = terminal_rewards(outcomes, versions)[0]
        roles = (ModelRole.COMBAT, ModelRole.RESOURCE, ModelRole.COMBAT)
        steps = tuple(RolloutStep(timeline_observation(index), EMPTY_PATH, (True,), 0, 0., 0., role,
                                  "episode", index, index, versions[role], gamma=.5, terminated=index == 2,
                                  reward=reward.final_reward if index == 2 else 0.) for index, role in enumerate(roles))
        episode = EpisodeTrajectory("episode", steps, timeline_observation(3, done=True), "game_over", terminal_reward=reward)
        buffer = CombatReplayBuffer(CombatSILConfig(buffer_capacity=3, max_sample_age=2))
        buffer.record([episode], iteration=1)
        self.assertFalse(buffer.historical(1))
        archived = buffer.historical(2)
        self.assertEqual([sample.step for sample in archived], list(episode.for_model(ModelRole.COMBAT)))
        self.assertEqual([sample.historical_return for sample in archived], [reward.final_reward * .25, reward.final_reward])
        self.assertTrue(all(sample.terminal_reward is reward and sample.group_rank == 2 for sample in archived))
        self.assertTrue(all(sample.age_at(2) == 1 and sample.step.policy_version == versions.combat for sample in archived))

        buffer.record([episode], iteration=2)
        self.assertEqual(len(buffer), 3)
        self.assertEqual([sample.collected_iteration for sample in buffer.historical(3)], [1, 2, 2])
        self.assertEqual([sample.collected_iteration for sample in buffer.historical(4)], [2, 2])
        buffer.record([], iteration=5)
        self.assertEqual(len(buffer), 0)


class RoutedPPOTrainerTest(unittest.TestCase):
    def test_real_engine_updates_and_publication(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(71)
        with VecEnv(2) as env:
            vocab = env.envs[0].entity_vocabulary()
            entity_cfg = EntityModelConfig(len(vocab), 16, 1, 4, 32, True, 0., 16, 16, 32)
            map_cfg = MapPolicyConfig(state_hidden_size=16, state_layers=1, state_ffn_dimension=32,
                                      path_hidden_size=16, path_layers=1, path_ffn_dimension=32,
                                      gnn_hidden_size=8, policy_hidden_size=16, critic_hidden_size=16)
            models = (CombatModel(entity_cfg), ResourceModel(entity_cfg), MapPolicyModel(vocab, map_cfg))
            config = RoutedPPOConfig(
                combat=PPOConfig(minibatch_size=16, target_kl=None),
                resource=PPOConfig(minibatch_size=512, learning_rate=.03, target_kl=1e-5),
                map=PPOConfig(minibatch_size=4, epochs=1, target_kl=None),
                sil=CombatSILConfig(replay_update_ratio=.5, replay_batch_size=16, value_loss_coefficient=0.0),
            )
            trainer = RoutedPPOTrainer(*models, config=config, seed=6)
            ppo_models = deepcopy(models)
            ppo_only = RoutedPPOTrainer(*ppo_models, config=replace(config, sil=CombatSILConfig(loss_coefficient=0.0)), seed=6)
            collector = GroupRolloutCollector(env, k=2)
            published = trainer.policies
            old_biases = [model.critic_head[-1].bias.detach().clone() for model in models]
            game_seeds = ("ZDGRP", "ZDSMOKE")
            result = trainer.run_iteration(collector, game_seeds, character="DEFECT", ascension=0, policy_seed=5)
            self.assertEqual(tuple(group.game_seed for group in result.groups), game_seeds)
            for group in result.groups:
                outcomes = tuple(GameResult(episode.final_observation.floor, episode.final_observation.victory,
                                            episode.act2_combat_wins,
                                            act1_cleared=episode.final_observation.act >= 1 or episode.final_observation.victory,
                                            act2_cleared=episode.final_observation.act >= 2 or episode.final_observation.victory)
                                 for episode in group.batch.episodes)
                self.assertEqual(len(outcomes), collector.k)
                self.assertTrue(all(episode.terminal_reward.group_results == outcomes for episode in group.batch.episodes))
            self.assertEqual(trainer.training_step, 1)
            self.assertEqual(result.versions, PolicyVersions(1, 1, 1))
            self.assertTrue(all(group.batch.versions == published.versions for group in result.groups))
            for role, model, bias in zip(ModelRole, models, old_biases):
                observed = sum(len(episode.for_model(role)) for group in result.groups for episode in group.batch.episodes)
                self.assertGreater(observed, 0)
                stats = result.stats[role]
                self.assertEqual(stats.samples, observed)
                if role == ModelRole.RESOURCE:
                    self.assertTrue(stats.early_stopped)
                    self.assertEqual(stats.updates, 1)
                else:
                    self.assertFalse(stats.early_stopped)
                    self.assertEqual(stats.updates, config[role].epochs * ceil(observed / config[role].minibatch_size))
                self.assertTrue(all(isfinite(measure) for measure in (stats.gradient_norm, stats.approx_kl, stats.entropy,
                                                                     stats.clip_fraction, stats.value_loss)))
                self.assertFalse(torch.equal(model.critic_head[-1].bias, bias))
                self.assertTrue(torch.equal(published._models[role].critic_head[-1].bias, bias))
            self.assertGreater(result.stats[ModelRole.COMBAT].updates, result.stats[ModelRole.RESOURCE].updates)
            map_stats = result.stats[ModelRole.MAP]
            self.assertEqual(map_stats.environment.actor_samples, 0)
            self.assertGreater(map_stats.virtual.samples, map_stats.environment.samples)
            self.assertGreater(map_stats.virtual.actor_samples, 0)
            self.assertLess(map_stats.virtual.actor_samples, map_stats.virtual.samples)
            chronological = [s for g in result.groups for e in g.batch.episodes for s in e.steps]
            self.assertEqual(trainer.environment_interactions, sum(s.step_type == StepType.ENVIRONMENT for s in chronological))
            self.assertTrue(all(state["state"] for state in trainer.state_dict()["optimizers"].values()))
            self.assertEqual(result.sil.replay.batches, 0)
            self.assertGreater(result.sil.buffer_size, 0)
            ppo_only.update(result.groups)
            with self.assertRaisesRegex(ValueError, "当前发布"):
                trainer.update(result.groups)

            resumed_models = deepcopy(models)
            resumed = RoutedPPOTrainer(*resumed_models, config=config, seed=99)
            resumed.load_state_dict(deepcopy(trainer.state_dict()))

            following = trainer.run_iteration(collector, ("ZDGRP",), character="DEFECT", ascension=0, policy_seed=7)
            self.assertEqual(following.groups[0].batch.versions, result.versions)
            self.assertEqual(following.versions, PolicyVersions(2, 2, 2))
            ppo_only.update(following.groups)
            replay = following.sil.replay
            budget = int((result.stats[ModelRole.COMBAT].updates + following.stats[ModelRole.COMBAT].updates) * .5)
            self.assertGreater(replay.updates, 0)
            self.assertLessEqual(replay.batches, budget)
            self.assertIsNone(replay.value_loss)
            self.assertEqual(set(replay.sampled_ages), {1})
            self.assertEqual(following.sil.previous_final_floors, result.sil.current_final_floors)
            self.assertEqual(following.sil.historical_final_floors, result.sil.current_final_floors)
            self.assertEqual(ppo_only.sil_stats.buffer_size, 0)
            for online, control in zip(models[1:], ppo_models[1:]):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(online.parameters(), control.parameters())))
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(models[0].parameters(), ppo_models[0].parameters())))
            self.assertTrue(all(torch.equal(a, b) for a, b in
                                zip(models[0].critic_head.parameters(), ppo_models[0].critic_head.parameters())))
            self.assertEqual(resumed.update(following.groups), following.stats)
            self.assertEqual(resumed.sil_stats, following.sil)
            self.assertEqual(resumed.policies.versions, following.versions)
            self.assertEqual(resumed.environment_interactions, trainer.environment_interactions)
            for online, restored in zip(models, resumed_models):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(online.parameters(), restored.parameters())))

            # Even with existing Adam momentum, a batch without positive errors takes no SIL step.
            history = trainer._combat_replay.historical(3)
            no_positives = [replace(sample, historical_return=-1e6) for sample in history]
            control_weights = [parameter.detach().clone() for parameter in models[0].parameters()]
            empty_update = update_combat_sil(models[0], trainer._optimizers[ModelRole.COMBAT], no_positives, config.sil,
                                             batches=1, iteration=3, rng=np.random.default_rng(17), max_grad_norm=1.)
            self.assertEqual(empty_update.updates, 0)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(models[0].parameters(), control_weights)))


if __name__ == "__main__":
    unittest.main()

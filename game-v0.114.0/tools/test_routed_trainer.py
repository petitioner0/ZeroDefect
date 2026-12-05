"""Check mixed-timeline GAE and actual PPO updates on all three policies."""
from copy import deepcopy
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import Obs, VecEnv
from sts2env.protocol import HEADER_INTS
from sts2rl.combat_sil import CombatReplayBuffer, CombatSILConfig, sil_losses, update_combat_sil
from sts2rl.decision_router import ModelRole
from sts2rl.entity_models import CombatModel, EntityModelConfig, ResourceModel
from sts2rl.group_rollout import GroupRolloutCollector
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel
from sts2rl.routed_rollout import EMPTY_PATH, EpisodeTrajectory, PolicyVersions, RolloutStep, StepType
from sts2rl.routed_trainer import PPOConfig, RoutedPPOConfig, RoutedPPOTrainer, decision_gae
from sts2rl.terminal_reward import GameResult, terminal_rewards


def timeline_observation(step: int, done: bool = False) -> Obs:
    header = np.zeros(HEADER_INTS, np.int32)
    header[4:6] = done
    header[13] = step
    empty = np.empty((0, 0))
    return Obs(header, empty, empty, empty, empty, empty)


class DecisionGAETest(unittest.TestCase):
    def test_per_step_gae_crosses_plan_execution_and_model_boundaries(self) -> None:
        combat, resource, map_role = ModelRole
        versions = PolicyVersions(1, 2, 3)
        sequence = [(0, map_role, .25), (0, map_role, .5), (0, map_role, 1.),
                    (1, combat, 2.), (2, resource, 1.)]
        steps = tuple(RolloutStep(
            timeline_observation(time), EMPTY_PATH, (True,), 0, 0., value, role, "episode", time, i, versions[role],
            step_type=StepType.VIRTUAL if i < 2 else StepType.ENVIRONMENT,
            gamma=1. if i < 2 else .5, gae_lambda=1. if i < 2 else .5,
            reward=3. if i == 4 else 0., terminated=i == 4,
        ) for i, (time, role, value) in enumerate(sequence))
        episode = EpisodeTrajectory("episode", steps, timeline_observation(3, done=True), "game_over")
        trajectory = decision_gae(episode)
        np.testing.assert_array_equal(trajectory.rewards, (0., 0., 0., 0., 3.))
        np.testing.assert_allclose(trajectory.advantages, (.5, .25, -.25, -1., 2.))
        np.testing.assert_allclose(trajectory.returns, (.75, .75, .75, 1., 3.))
        shorter_trace = replace(episode, steps=(replace(steps[0], gae_lambda=.5), *steps[1:]))
        self.assertEqual(decision_gae(shorter_trace).advantages[0], .375)
        truncated = replace(episode, termination="step_limit", steps=steps[:3], bootstrap_value=2.)
        np.testing.assert_array_equal(decision_gae(truncated).returns, (1., 1., 1.))
        with self.assertRaisesRegex(ValueError, "截断自举价值"):
            decision_gae(replace(truncated, bootstrap_value=None))


class CombatSILTest(unittest.TestCase):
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
                outcomes = tuple(GameResult(episode.final_observation.floor, episode.final_observation.victory)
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

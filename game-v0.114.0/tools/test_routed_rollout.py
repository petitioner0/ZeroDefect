"""在真实引擎上验证独立策略采样、房间用药和 PPO 行为概率重算。"""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, VecEnv
from sts2rl.decision_router import ModelRole, route_decision
from sts2rl.entity_models import CombatModel, EntityModelConfig, ResourceModel, StrategicPath
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel
from sts2rl.policy_observation import CARD_REWARD_SKIP_ID, _IDS
from sts2rl.routed_rollout import PolicyVersions, RolloutOptions, RolloutPolicies, RoutedRolloutCollector, StepType, collate_ppo
from sts2rl.routed_trainer import decision_gae


class RoutedRolloutTest(unittest.TestCase):
    def test_card_reward_override_executes_legal_skip_with_effective_log_probability(self) -> None:
        collector = RoutedRolloutCollector(None, RolloutOptions(card_reward_pick_to_skip_probability=.5))
        obs = SimpleNamespace(decision=DecisionKind.CARD_REWARD, num_actions=3, cand_ints=np.array([
            [ActionKind.PICK_CARD_REWARD, 1, -1, 0, 0],
            [ActionKind.CARD_REWARD_ALT, -1, -1, CARD_REWARD_SKIP_ID, 0],
            [ActionKind.CARD_REWARD_ALT, -1, -1, _IDS["ALT:REROLL"], 0],
        ]))
        generator = torch.Generator().manual_seed(175)
        log_probs = torch.tensor([.7, .2, .1]).log()
        expected = torch.tensor([.35, .55, .1]).log()
        for _ in range(512):
            action, log_prob = collector._sample_action(obs, log_probs, generator, .5)
            self.assertAlmostEqual(log_prob, expected[action].item(), places=6)
        profile = collector.profile
        self.assertAlmostEqual(profile.card_reward_forced_skips / profile.card_reward_picks_eligible_for_skip,
                               .5, delta=.12)
        previous_overrides = profile.card_reward_forced_skips
        obs.cand_ints[1, 3] = 0
        action, log_prob = collector._sample_action(obs, torch.tensor([0., -torch.inf, -torch.inf]), generator, .5)
        self.assertEqual((action, log_prob), (0, 0.0))
        self.assertEqual(profile.card_reward_forced_skips, previous_overrides)

    def test_use_potion_only_after_entering_room(self) -> None:
        with VecEnv(2, compact=True) as env:
            first = env.envs[0]
            first.reset_combat({"character": "DEFECT", "encounter": "weak", "seed": "ZDROOMPOTION",
                                "potions": ["FRUIT_JUICE"]})
            request = {"mode": "run", "character": "DEFECT", "ascension": 0, "seed": "ZDROOMPOTION",
                       "act_start": {"act": 1, "player": first.player()["snapshot"]}}
            mixed, routed = env.reset([request, dict(request, map_moves_only=True)])
            self.assertEqual(mixed.decision, DecisionKind.MAP)
            self.assertIn(ActionKind.USE_POTION, {action.kind for action in mixed.actions})
            self.assertEqual(route_decision(routed), ModelRole.MAP)
            self.assertEqual([action for action in mixed.actions if action.kind == ActionKind.MAP_MOVE], list(routed.actions))

            destination = next(node for node in routed.map.nodes if node.entity.instance_id == routed.actions[0].source)
            room = env.envs[1].step_map_node(destination.node_id)
            self.assertEqual(route_decision(room), ModelRole.RESOURCE)
            potion = next(action for action in room.actions if action.kind == ActionKind.USE_POTION)
            used = env.envs[1].step(potion.action_index)
            self.assertGreater(used.max_hp, room.max_hp)

    def test_rollout_cohort_and_behavior_replay(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(112)
        with VecEnv(2) as env:
            vocab = env.envs[0].entity_vocabulary()
            cfg = EntityModelConfig(len(vocab), 16, 1, 4, 32, True, 0., 16, 16, 32)
            map_cfg = MapPolicyConfig(state_hidden_size=16, state_layers=1, state_ffn_dimension=32,
                                      path_hidden_size=16, path_layers=1, path_ffn_dimension=32,
                                      gnn_hidden_size=8, policy_hidden_size=16, critic_hidden_size=16)
            models = (CombatModel(cfg).eval(), ResourceModel(cfg).eval(), MapPolicyModel(vocab, map_cfg).eval())
            versions = PolicyVersions(3, 4, 5)
            policies = RolloutPolicies(*models, versions)
            # Updating the source models after publication must not affect behavior values.
            biases = [model.critic_head[-1].bias for model in models]
            original_biases = [bias.detach().clone() for bias in biases]
            with torch.no_grad():
                for bias in biases:
                    bias.add_(500.)
            collector = RoutedRolloutCollector(env)
            batch = collector.collect([
                {"mode": "run", "character": "DEFECT", "ascension": 0, "seed": "ZDSMOKE"},
                {"mode": "combat", "spec": {"character": "DEFECT", "encounter": "weak", "seed": "ZDROLLOUT"}},
            ], policies, max_steps=450, policy_seeds=(112, 113))
            truncated, = collector.collect([
                {"mode": "run", "character": "DEFECT", "ascension": 0, "seed": "ZDSMOKE"},
            ], policies, max_steps=2, policy_seeds=(112,)).episodes
            with torch.no_grad():
                for bias, original in zip(biases, original_biases):
                    bias.copy_(original)

        run, combat = batch.episodes
        self.assertNotEqual(run.episode_id, combat.episode_id)
        for episode in batch.episodes:
            self.assertEqual(episode.termination, "game_over", episode.error)
            self.assertTrue(episode.final_observation.done)
            physical = [step for step in episode.steps if step.step_type == StepType.ENVIRONMENT]
            self.assertEqual([step.environment_step for step in physical], list(range(len(physical))))
            self.assertTrue(physical[-1].terminated)
            for role in ModelRole:
                records = episode.for_model(role)
                self.assertEqual([step.model_step for step in records], list(range(len(records))))
                self.assertTrue(all(step.policy_version == versions[role] for step in records))

        self.assertGreater(len(run.for_model(ModelRole.MAP)), 1)
        map_targets = decision_gae(run)[ModelRole.MAP][0].steps
        ancient_plans = 0
        previous_plan = []
        for index, step in enumerate(run.steps):
            if step.step_type == StepType.VIRTUAL:
                self.assertEqual((step.gamma, step.reward, step.terminated), (1.0, 0.0, False))
                previous_plan.append(step)
            if step.model == ModelRole.RESOURCE and step.observation.ancient_relic_offer and previous_plan:
                self.assertIsNone(step.selected_path)
                self.assertTrue(all(virtual.observation is step.observation for virtual in previous_plan))
                self.assertEqual({virtual.environment_step for virtual in previous_plan}, {step.environment_step})
                self.assertNotIn(ActionKind.MAP_MOVE, {action.kind for action in step.observation.actions})
                selected_types = tuple(virtual.map_decision.choices[virtual.action_index].node_type
                                       for virtual in previous_plan)
                self.assertEqual(step.strategic_path.nodes, selected_types)
                self.assertTrue(all(any(target is virtual for target in map_targets) for virtual in previous_plan))
                previous_plan.clear()
                ancient_plans += 1
            if step.selected_path is not None:
                choice = step.selected_path
                following = run.steps[index + 1]
                self.assertEqual(len(previous_plan), len(choice.node_type_ids))
                self.assertTrue(all(virtual.observation is step.observation for virtual in previous_plan))
                self.assertIn(choice.next_node_id, {n.node_id for n in following.observation.map.nodes if n.current})
                self.assertEqual(following.strategic_path.node_type_ids, choice.node_type_ids)
                previous_plan.clear()
        self.assertEqual(truncated.termination, "step_limit")
        self.assertEqual(sum(s.step_type == StepType.ENVIRONMENT for s in truncated.steps), 2)
        self.assertFalse(truncated.steps[-1].terminated)
        cutoff_decision = next(step for step in run.steps if step.environment_step == 2)
        self.assertAlmostEqual(truncated.bootstrap_value, cutoff_decision.old_value, places=5)
        cutoff_targets = decision_gae(truncated)
        for role in (ModelRole.RESOURCE, ModelRole.MAP):
            recorded = truncated.for_model(role)
            expected = recorded if cutoff_decision.model == role else recorded[:-1]
            self.assertEqual(tuple(step for chain in cutoff_targets[role] for step in chain.steps), expected)
            if expected and cutoff_decision.model == role:
                self.assertAlmostEqual(cutoff_targets[role][-1].returns[-1], truncated.bootstrap_value, places=5)
        self.assertGreaterEqual(ancient_plans, 1)
        self.assertTrue(run.steps[0].observation.ancient_relic_offer)
        self.assertEqual((run.steps[0].model, run.steps[0].step_type), (ModelRole.MAP, StepType.VIRTUAL))
        self.assertTrue(all(step.model == ModelRole.COMBAT and not step.strategic_path.valid_mask for step in combat.steps))

        for model in models:
            ppo = collate_ppo([batch], model)
            logp, value, _ = ppo.evaluate(model)
            torch.testing.assert_close(logp, ppo.old_log_prob, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(value, ppo.old_value, atol=1e-5, rtol=1e-5)
            if ppo.strategic_path is not None:
                path = ppo.strategic_path
                empty_path = StrategicPath(torch.zeros_like(path.node_type_ids), torch.zeros_like(path.valid_mask))
                _, empty_value, _ = replace(ppo, strategic_path=empty_path).evaluate(model)
                self.assertFalse(torch.allclose(value, empty_value))
            (-logp.mean() + value.mean()).backward()
        self.assertIsNotNone(models[2].gnn.update.weight.grad)

        with self.assertRaisesRegex(ValueError, "三模型采样版本"):
            collate_ppo([batch, replace(batch, versions=PolicyVersions(3, 4, 6))], models[0])


if __name__ == "__main__":
    unittest.main()

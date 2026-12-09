"""Check terminal-only reward semantics and real-engine same-seed group collection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import VecEnv
from sts2rl.entity_models import CombatModel, EntityModelConfig, ResourceModel
from sts2rl.group_rollout import GroupRolloutCollector
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel
from sts2rl.routed_rollout import (EpisodeTrajectory, PolicyVersions, RolloutBatch, RolloutOptions, RolloutPolicies,
                                    RoutedRolloutCollector)
from sts2rl.terminal_reward import GameResult, TerminalRewardConfig, terminal_rewards


VERSIONS = PolicyVersions(1, 2, 3)


class TerminalRewardTest(unittest.TestCase):
    def test_act1_gate_uses_act_clear_instead_of_final_floor(self) -> None:
        results = (GameResult(10, False), GameResult(17, False),
                   GameResult(17, False, act1_cleared=True), GameResult(50, True))
        gated = terminal_rewards(results, VERSIONS, config=TerminalRewardConfig(require_act1_clear=True))
        self.assertEqual([r.rank_reward for r in gated], [-1., 0., 0., 1.])
        self.assertEqual([r.final_reward for r in gated], [-1., -1., 0., 1.])

    def test_act2_win_gate_applies_after_group_ranking(self) -> None:
        results = (
            GameResult(15, False, 0), GameResult(22, False, 2),
            GameResult(23, False, 3), GameResult(50, True, 3),
        )
        original = terminal_rewards(results, VERSIONS)
        gated = terminal_rewards(results, VERSIONS, config=TerminalRewardConfig(min_act2_combat_wins=3))
        self.assertEqual([r.rank_reward for r in gated], [r.rank_reward for r in original])
        self.assertEqual([r.final_reward for r in gated],
                         [-1., -1., original[2].final_reward, original[3].final_reward])

    def test_act2_boss_gate_requires_act_clear(self) -> None:
        results = (GameResult(17, False, act1_cleared=True), GameResult(33, False, 3, act1_cleared=True),
                   GameResult(34, False, act2_cleared=True), GameResult(50, True))
        original = terminal_rewards(results, VERSIONS)
        gated = terminal_rewards(results, VERSIONS, config=TerminalRewardConfig(require_act2_clear=True))
        self.assertEqual([r.final_reward for r in gated], [-1., -1., original[2].final_reward, 1.])

    def test_act2_boss_hp_gate_uses_inclusive_boundary_or_clear(self) -> None:
        outcomes = (GameResult(30, False), GameResult(33, False, act2_boss_health=(101, 400)),
                    GameResult(33, False, act2_boss_health=(100, 400)),
                    GameResult(34, False, act2_boss_health=(80, 321)), GameResult(45, False, act2_cleared=True),
                    GameResult(49, True))
        original = terminal_rewards(outcomes, VERSIONS)
        config = TerminalRewardConfig(max_act2_boss_remaining_hp_ratio=.25)
        gated = terminal_rewards(outcomes, VERSIONS, config=config)
        self.assertEqual([row.final_reward for row in gated], [-1., -1., *(row.final_reward for row in original[2:])])

    def test_pairwise_ranking_ties_and_win_override(self) -> None:
        results = (GameResult(10, False), GameResult(4, False), GameResult(49, True),
                   GameResult(10, False), GameResult(51, True), GameResult(11, False))
        rewards = terminal_rewards(results, VERSIONS)
        self.assertEqual([r.rank_reward for r in rewards], [-.4, -1., .8, -.4, .8, .2])
        self.assertEqual([r.win_reward for r in rewards], [-1., -1., 1., -1., 1., -1.])
        self.assertEqual([r.final_reward for r in rewards], [-.4, -1., 1., -.4, 1., .2])
        self.assertAlmostEqual(sum(r.rank_reward for r in rewards), 0.)
        self.assertTrue(all(r.group_results == results and r.policy_versions == VERSIONS for r in rewards))

    def test_all_equal_and_binary_switch(self) -> None:
        for results, final in [([GameResult(9, False)] * 3, 0.),
                               ([GameResult(floor, True) for floor in (40, 41, 42)], 1.)]:
            rewards = terminal_rewards(results, VERSIONS)
            self.assertTrue(all(r.rank_reward == 0. and r.final_reward == final for r in rewards))

        results = (GameResult(9, False), GameResult(10, False), GameResult(8, True))
        config = TerminalRewardConfig(alpha=.25, binary_win_rate_threshold=.4)
        at_threshold = terminal_rewards(results, VERSIONS, config=config, observed_win_rate=.4)
        self.assertEqual([r.alpha for r in at_threshold], [.25] * 3)
        self.assertEqual([r.final_reward for r in at_threshold], [-1., -.25, 1.])
        above = terminal_rewards(results, VERSIONS, config=config, observed_win_rate=.41)
        self.assertEqual([r.alpha for r in above], [1.] * 3)
        self.assertEqual([r.final_reward for r in above], [-1., -1., 1.])
        self.assertEqual([r.rank_reward for r in at_threshold], [r.rank_reward for r in above])
        with self.assertRaises(ValueError):
            terminal_rewards(results[:1], VERSIONS)


class GroupRolloutTest(unittest.TestCase):
    def test_card_skip_rate_is_drawn_once_for_each_group(self) -> None:
        choices = (0., .1, .2, .3, .4, .5)
        collector = GroupRolloutCollector([None], k=3, options=RolloutOptions(card_reward_pick_to_skip_choices=choices))
        game_seeds = tuple(f"GROUP{i}" for i in range(12))
        with patch.object(collector._collector, "collect", return_value=RolloutBatch(VERSIONS, ())) as sample:
            with self.assertRaisesRegex(RuntimeError, "缺少真实终局"):
                collector.collect_many(None, character="DEFECT", ascension=0, game_seeds=game_seeds, policy_seed=175)
        rates = sample.call_args.kwargs["card_reward_skip_probabilities"]
        self.assertEqual(len(rates), 3 * len(game_seeds))
        self.assertTrue(set(rates).issubset(choices))
        self.assertGreater(len(set(rates)), 1)
        for offset in range(0, len(rates), 3):
            self.assertEqual(rates[offset:offset+3], [rates[offset]] * 3)

    def test_incomplete_wave_cannot_be_ranked(self) -> None:
        incomplete = EpisodeTrajectory("stuck", (), None, "stuck")
        collector = GroupRolloutCollector([None], k=2)
        with patch.object(collector._collector, "collect", return_value=RolloutBatch(VERSIONS, (incomplete,))):
            with self.assertRaisesRegex(RuntimeError, "缺少真实终局"):
                collector.collect(None, character="DEFECT", ascension=0, game_seed="ZDGRP")

    def test_shared_game_seed_and_independent_sampling_across_waves(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(71)
        game_seed = "ZDGRP"
        with VecEnv(2) as env:
            vocab = env.envs[0].entity_vocabulary()
            cfg = EntityModelConfig(len(vocab), 16, 1, 4, 32, True, 0., 16, 16, 32)
            map_cfg = MapPolicyConfig(state_hidden_size=16, state_layers=1, state_ffn_dimension=32,
                                      path_hidden_size=16, path_layers=1, path_ffn_dimension=32,
                                      gnn_hidden_size=8, policy_hidden_size=16, critic_hidden_size=16)
            policies = RolloutPolicies(CombatModel(cfg), ResourceModel(cfg), MapPolicyModel(vocab, map_cfg), VERSIONS)
            self.assertEqual(GroupRolloutCollector(env).k, 16)
            rng_before = torch.random.get_rng_state()
            group = GroupRolloutCollector(env, k=3).collect(policies, character="DEFECT", ascension=0,
                                                           game_seed=game_seed, policy_seed=175)
            self.assertEqual(group.game_seed, game_seed)
            self.assertEqual(group.batch.versions, VERSIONS)
            self.assertEqual(len(set(group.policy_seeds)), 3)
            episodes = group.batch.episodes
            self.assertEqual(len({episode.episode_id for episode in episodes}), 3)
            self.assertEqual(len(episodes), 3)
            self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

            replay, = RoutedRolloutCollector(env).collect([
                {"mode": "run", "character": "DEFECT", "ascension": 0, "seed": game_seed},
            ], policies, policy_seeds=[group.policy_seeds[1]]).episodes
            actions = [tuple(step.action_index for step in episode.steps) for episode in episodes]
            self.assertGreater(len(set(actions)), 1)
            self.assertEqual(tuple(step.action_index for step in replay.steps), actions[1])

        initial = episodes[0].steps[0].observation
        group_results = tuple(GameResult(episode.final_observation.floor, episode.final_observation.victory,
                                         episode.act2_combat_wins,
                                         act1_cleared=episode.final_observation.act >= 1 or episode.final_observation.victory,
                                         act2_cleared=episode.final_observation.act >= 2 or episode.final_observation.victory)
                              for episode in episodes)
        for episode, result in zip(episodes, group_results):
            self.assertEqual(episode.termination, "game_over")
            self.assertEqual(episode.terminal_reward.result, result)
            self.assertEqual(episode.terminal_reward.group_results, group_results)
            self.assertEqual(episode.terminal_reward.policy_versions, VERSIONS)
            self.assertTrue(all(step.policy_version == VERSIONS[step.model] for step in episode.steps))
            observation = episode.steps[0].observation
            np.testing.assert_array_equal(observation.tok_ints, initial.tok_ints)
            np.testing.assert_array_equal(observation.tok_feats, initial.tok_feats)
            np.testing.assert_array_equal(observation.cand_ints, initial.cand_ints)
        self.assertAlmostEqual(sum(episode.terminal_reward.rank_reward for episode in episodes), 0.)


if __name__ == "__main__":
    unittest.main()

"""Verify legal prefixes, bounded lookahead, per-step masking and map gradients."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, EntityVocabulary, Obs, TokenKind, Zone
from sts2env.protocol import CAND_FEATS, FORMAT_VERSION, HEADER_INTS, TOK_FEATS, TOK_PRIV
from sts2rl.entity_models import StrategicPath
from sts2rl.map_gnn import MapTopology
from sts2rl.map_planning import PlanningGraph
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel, collate_map_steps


VOCAB = EntityVocabulary(("<pad>", "<unk>", "MAPNODE:Ancient", "MAPNODE:Monster", "MAPNODE:Elite",
                          "MAPNODE:RestSite", "MAPNODE:Boss", "CHARACTER.DEFECT"), {})
CONFIG = MapPolicyConfig(state_hidden_size=16, state_layers=1, state_ffn_dimension=32,
                         path_hidden_size=16, path_layers=2, path_ffn_dimension=32,
                         gnn_hidden_size=8, policy_hidden_size=16, critic_hidden_size=16,
                         path_max_length=6, path_batch_size=2)


def frame(first_rows=(2, 3), current_row=1, boots=0) -> Obs:
    points = ((0, 0, 2, ((1, 0), (1, 1))),
              (1, 0, 3, ((2, 0), (2, 1), (2, 2))), (1, 1, 3, ((2, 1),)),
              (2, 0, 3, ((3, 0),)), (2, 1, 3, ((3, 1),)), (2, 2, 3, ()),
              (3, 0, 4, ((4, 0),)), (3, 1, 5, ((4, 0),)),
              (4, 0, 6, ((5, 0),)), (5, 0, 6, ()))
    tokens = np.array([[TokenKind.GLOBAL, 7, 0, -1, 0],
                       *[[TokenKind.MAP_NODE, type_id, 0, -1, 0] for _, _, type_id, _ in points]], np.int32)
    features = np.zeros((len(tokens), TOK_FEATS), np.float32)
    for i, (layer, col, _, children) in enumerate(points, 1):
        features[i, :6] = (layer, col, i == current_row, i in first_rows, i == current_row, len(children))
        features[i, 6:6 + 2 * len(children)] = np.array(children).ravel()
    candidates = np.array([[ActionKind.MAP_MOVE, i, -1, 0, 0] for i in first_rows], np.int32)
    header = np.zeros(HEADER_INTS, np.int32)
    header[:4] = [FORMAT_VERSION, DecisionKind.MAP, len(tokens), len(candidates)]
    return Obs(header, tokens, features, np.zeros((len(tokens), TOK_PRIV), np.float32),
               candidates, np.zeros((len(candidates), CAND_FEATS), np.float32),
               map_boss_node_id=5 << 16, map_free_travel_uses=boots)


def graph(obs: Obs) -> PlanningGraph:
    return PlanningGraph(obs, MapTopology.from_map(obs.map), CONFIG.path_max_length)


class MapPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(27)
        self.model = MapPolicyModel(VOCAB, CONFIG).eval()

    def test_extended_map_state_matches_rollout_and_ppo(self) -> None:
        obs = frame()
        obs.header[8:10] = (30, 60)
        cards = np.array([[TokenKind.CARD, 2, Zone.DECK, -1, 0],
                          [TokenKind.CARD, 2, Zone.DECK, -1, 0]], dtype=np.int32)
        features = np.zeros((2, TOK_FEATS), dtype=np.float32)
        features[0, 3] = 1
        obs = replace(obs, tok_ints=np.concatenate((obs.tok_ints, cards)),
                      tok_feats=np.concatenate((obs.tok_feats, features)))
        preview = replace(obs, header=obs.header.copy())
        preview.header[1] = DecisionKind.EVENT
        observations = [obs, preview]
        model = MapPolicyModel(VOCAB, replace(CONFIG, extended_observation=True)).eval()
        batch = collate_map_steps(observations, [graph(o).initial for o in observations], 4, extended_observation=True)
        inputs = []
        hook = model.state_encoder.projections["state"].register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        try:
            with torch.inference_mode():
                model.plan(observations)
                model.score(batch)
        finally:
            hook.remove()
        expected = torch.tensor([[.5, 30, 2, 1], [.5, 30, 2, 1]])
        expected[:, 1:] = expected[:, 1:].log1p()
        for values in inputs:
            torch.testing.assert_close(values[:, -5:-1], expected)
            torch.testing.assert_close(values[:, -1], torch.tensor([0., 1.]))

    def test_exhaustive_lookahead_merges_prefixes_rejects_dead_ends_and_reaches_final_boss(self) -> None:
        planner = graph(frame())
        first, second = planner.initial.choices
        self.assertEqual((first.token, second.token), (65536, 65537))
        self.assertEqual(first.node_type, second.node_type)
        self.assertEqual(planner.lookahead(first, 2), ((3, 3),))
        self.assertEqual(planner.lookahead(first, 4), ((3, 3, 4, 6), (3, 3, 5, 6)))
        self.assertEqual(planner.lookahead(first, 6), ((3, 3, 4, 6, 6), (3, 3, 5, 6, 6)))
        self.assertEqual(planner.lookahead(second, 6), ((3, 3, 5, 6, 6),))
        decision = planner.advance(planner.initial, 0)
        self.assertEqual(len(decision.choices), 1)
        self.assertEqual(decision.choices[0].node_ids, (131072, 131073))
        decision = planner.advance(decision, 0)
        self.assertEqual(tuple(choice.token for choice in decision.choices), (4, 5))
        decision = planner.advance(decision, 0)
        decision = planner.advance(decision, 0)
        self.assertFalse(decision.ready_to_execute)
        decision = planner.advance(decision, 0)
        self.assertTrue(decision.ready_to_execute)
        self.assertEqual(decision.prefix, (3, 3, 4, 6, 6))

    def test_winged_boots_are_spent_only_in_virtual_reachability(self) -> None:
        planner = graph(frame(first_rows=(4, 5, 6), current_row=3, boots=1))
        self.assertEqual(len(planner.initial.choices), 2)  # the extra edge to the dead end is unusable
        extra, ordinary = planner.initial.choices
        self.assertEqual(extra.reachable, ((131072, 0),))
        self.assertEqual(ordinary.reachable, ((131073, 1),))
        self.assertEqual(planner.lookahead(extra, 4), ((3, 4, 6, 6),))
        self.assertEqual(planner.lookahead(ordinary, 4), ((3, 4, 6, 6), (3, 5, 6, 6)))

    @torch.inference_mode()
    def test_equal_logits_give_equal_first_hop_mass_and_mask_padding(self) -> None:
        for parameter in self.model.candidate_head.parameters():
            parameter.zero_()
        observations = [frame(), frame((3,))]
        decisions = [graph(obs).initial for obs in observations]
        batch = collate_map_steps(observations, decisions, 4)
        logits, _ = self.model.score(batch)
        self.assertEqual(batch.steps.path_counts.tolist(), [2, 1, 1])
        torch.testing.assert_close(logits.softmax(-1), torch.tensor([[.5, .5], [1., 0.]]))
        self.assertTrue(torch.isneginf(logits[~batch.steps.action_mask]).all())

    @torch.inference_mode()
    def test_map_state_excludes_combat_records(self) -> None:
        obs = frame()
        extra = replace(obs, tok_ints=np.vstack((obs.tok_ints, [TokenKind.CARD, 4, Zone.HAND, -1, 0])),
                        tok_feats=np.vstack((obs.tok_feats, np.ones((1, TOK_FEATS), dtype=np.float32))))
        batch = collate_map_steps([obs, extra], [graph(obs).initial, graph(extra).initial], 4)
        logits, values = self.model.score(batch)
        torch.testing.assert_close(logits[0], logits[1])
        torch.testing.assert_close(values[0], values[1])

    @torch.inference_mode()
    def test_batched_plan_encodes_entities_once_and_reaches_boss(self) -> None:
        obs = frame()
        with patch.object(self.model.state_encoder, "forward", wraps=self.model.state_encoder.forward) as encoder:
            plans = self.model.plan([obs, obs], parameter_version=0)
            self.assertEqual(encoder.call_count, 1)
        for plan in plans:
            self.assertEqual(plan.path.node_type_ids[-2:], (6, 6))
            self.assertEqual(len(plan.selections), len(plan.path.node_type_ids))
            self.assertEqual(plan.path.next_node_id, plan.execution.decision.choices[0].token)
            self.assertGreater(len({selection.value for selection in plan.selections}), 1)
            self.assertTrue(all(selection.log_prob == 0 for selection in plan.selections
                                if len(selection.decision.choices) == 1))

    @torch.inference_mode()
    def test_relative_positions_masking_and_chunking(self) -> None:
        ids = torch.tensor([[3, 4, 5, 6, -100], [3, 5, 4, 6, 5], [3, 4, 5, 6, 2]])
        mask = torch.tensor([[True, True, True, True, False]]).expand_as(ids)
        encoded = self.model.path_transformer(StrategicPath(ids, mask))
        self.assertFalse(torch.allclose(encoded[0], encoded[1]))
        torch.testing.assert_close(encoded[0], encoded[2])
        too_long = StrategicPath(torch.full((1, 7), 3), torch.ones(1, 7, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "地图策略上限 6"):
            self.model.path_transformer(too_long)
        obs = frame()
        batch = collate_map_steps([obs], [graph(obs).initial], 4)
        unchunked = MapPolicyModel(VOCAB, replace(CONFIG, path_batch_size=8)).eval()
        unchunked.load_state_dict(self.model.state_dict())
        torch.testing.assert_close(unchunked.score(batch), self.model.score(batch))

    def test_cache_invalidation_and_training_gradients(self) -> None:
        obs = frame()
        content = self.model.state_encoder.content_embedding
        self.assertIs(self.model.path_transformer.node_type_embedding, content)
        self.assertIs(self.model.gnn.node_type_embedding, content)
        batch = collate_map_steps([obs], [graph(obs).initial], 4)
        with patch.object(self.model.gnn, "forward", wraps=self.model.gnn.forward) as gnn:
            with torch.inference_mode():
                for _ in range(2):
                    self.model.plan([obs], parameter_version=4)
                content.weight.add_(1)
                self.model.plan([obs], parameter_version=4)
            self.assertEqual(gnn.call_count, 2)
            with self.assertRaisesRegex(ValueError, "rollout 拓扑缓存"):
                self.model.score(batch, parameter_version=4)
            logits, value = self.model.score(batch)
            self.assertEqual(gnn.call_count, 3)
        (-logits.log_softmax(-1)[0, 0] + value.square().mean()).backward()
        for parameter in (self.model.state_encoder.content_embedding.weight,
                          self.model.path_transformer.relative_position_embedding.weight,
                          self.model.gnn.node_type_embedding.weight,
                          self.model.candidate_head[0].weight, self.model.critic_head[0].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    @torch.inference_mode()
    def test_batched_topology_features_match_per_candidate_means(self) -> None:
        obs = frame()
        planner = graph(obs)
        first = planner.initial
        merged = planner.advance(first, 0)
        finished = merged
        while not finished.ready_to_execute:
            finished = planner.advance(finished, 0)
        extra = frame(first_rows=(4, 5, 6), current_row=3, boots=1)
        tokens = extra.tok_ints.copy()
        tokens[8, 1] = 4
        extra = replace(extra, tok_ints=tokens)
        decisions = (first, merged, finished, graph(extra).initial)
        batch = collate_map_steps([obs, obs, obs, extra], decisions, 4)
        expected = []
        for decision in decisions:
            encoded = self.model.gnn(decision.graph.topology)
            zero = encoded.values.new_zeros(encoded.values.shape[-1])
            origin = zero if decision.first_choice is None else encoded[decision.first_choice.token]
            nodes = tuple(dict.fromkeys(node for node, _ in decision.position))
            position = encoded.for_next_nodes(nodes).mean(0) if nodes else zero
            expected.extend(torch.cat((encoded.for_next_nodes(choice.node_ids).mean(0), origin, position))
                            for choice in decision.choices)
        with patch.object(self.model.path_context, "forward", wraps=self.model.path_context.forward) as context:
            self.model.score(batch)
        features = context.call_args.args[0][:, -3 * CONFIG.gnn_hidden_size:]
        torch.testing.assert_close(features, torch.stack(expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_cuda_prefixes_and_graph_replay_match_eager(self) -> None:
        observations = [frame(), frame(first_rows=(3,)), frame(first_rows=(4, 5, 6), current_row=3, boots=1)]

        def plan(model):
            return model.plan(observations, parameter_version=0,
                              generators=[torch.Generator().manual_seed(i) for i in (11, 27, 84)])

        def compare(actual, expected):
            for a, b in zip(actual, expected, strict=True):
                self.assertEqual(a.path, b.path)
                for left, right in zip((*a.selections, a.execution), (*b.selections, b.execution), strict=True):
                    self.assertEqual(left.action_index, right.action_index)
                    torch.testing.assert_close(torch.tensor([left.log_prob, left.value]),
                                               torch.tensor([right.log_prob, right.value]), atol=2e-5, rtol=2e-5)

        cpu = plan(self.model)
        self.model.cuda()
        eager = plan(self.model)
        compare(eager, cpu)
        self.model.enable_cuda_graphs()
        for _ in range(5):
            compare(plan(self.model), eager)
        self.assertGreater(self.model._score_graphs.hits, 0)


if __name__ == "__main__":
    unittest.main()

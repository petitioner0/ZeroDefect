"""Reverse DAG propagation, map adaptation, and rollout cache checks."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch
from torch.nn.functional import silu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ContentId, EntityObservation, EntityVocabulary, InstanceId, MapNode, MapObservation, NodeId, TokenKind, Zone
from sts2rl.map_gnn import MapTopology, ReverseDAGGNN, RolloutTopologyCache, TopologyNode


def node(node_id: int, node_type: int, layer: int, *successors: int) -> TopologyNode:
    return TopologyNode(NodeId(node_id), ContentId(node_type), layer, tuple(map(NodeId, successors)))


FORK = (node(10, 1, 0, 14, 13), node(13, 2, 1, 19), node(14, 2, 1, 18, 19),
        node(18, 3, 2, 19), node(19, 4, 3))


def encoder_with_known_weights() -> ReverseDAGGNN:
    model = ReverseDAGGNN(map(ContentId, range(1, 6)), hidden_size=2)
    with torch.no_grad():
        values = torch.arange(1, 6, dtype=torch.float32).expand(2, -1).T
        model.node_type_embedding.weight.copy_(values)
        model.update.weight.copy_(torch.eye(2).repeat(1, 2))
        model.update.bias.zero_()
    return model


class ReverseDAGGNNTest(unittest.TestCase):
    def test_aggregates_from_boss_once_and_looks_up_only_the_requested_nodes(self) -> None:
        model = encoder_with_known_weights()
        encoded = model(MapTopology(FORK))
        boss = silu(torch.full((2,), 4.0))
        middle = silu(3 + boss)
        left = silu(2 + boss)
        right = silu(2 + middle + boss)
        torch.testing.assert_close(encoded[NodeId(10)], silu(1 + left + right))
        torch.testing.assert_close(encoded[NodeId(19)], boss)
        next_ids = [NodeId(14), NodeId(13), NodeId(14)]
        torch.testing.assert_close(encoded.for_next_nodes(next_ids), torch.stack((right, left, right)))
        self.assertEqual(encoded.for_next_nodes([]).shape, (0, 2))

        changed_ancestor = MapTopology((replace(FORK[0], node_type_id=ContentId(5)), *FORK[1:]))
        torch.testing.assert_close(model(changed_ancestor).for_next_nodes(next_ids), encoded.for_next_nodes(next_ids))

    def test_permuting_nodes_or_successors_preserves_embeddings(self) -> None:
        model = encoder_with_known_weights()
        original = MapTopology(FORK)
        reordered = MapTopology(tuple(replace(n, successor_ids=n.successor_ids[::-1]) for n in reversed(FORK)))
        self.assertEqual(original, reordered)
        torch.testing.assert_close(model(original).values, model(reordered).values, rtol=0, atol=0)

    def test_shared_and_identical_separate_successors_can_look_the_same(self) -> None:
        root = node(0, 1, 0, 1, 2)
        shared = MapTopology((root, node(1, 2, 1, 3), node(2, 2, 1, 3), node(3, 3, 2, 5), node(5, 4, 3)))
        separate = MapTopology((root, node(1, 2, 1, 3), node(2, 2, 1, 4), node(3, 3, 2, 5),
                                node(4, 3, 2, 5), node(5, 4, 3)))
        model = encoder_with_known_weights()
        torch.testing.assert_close(model(shared)[NodeId(0)], model(separate)[NodeId(0)])

    def test_map_adapter_uses_only_type_and_permanent_links(self) -> None:
        start = EntityObservation(InstanceId(4), TokenKind.MAP_NODE, ContentId(2), Zone.NONE, None, ContentId(0))
        room = replace(start, instance_id=InstanceId(5), content_id=ContentId(3))
        boss = replace(start, instance_id=InstanceId(6), content_id=ContentId(4))
        points = (MapNode(start, (0, 0), False, True, False, ((1, 0),)),
                  MapNode(room, (1, 0), False, False, False, ((2, 0),)),
                  MapNode(room, (1, 1), False, False, False, ((2, 0),)),
                  MapNode(boss, (2, 0), False, False, False, ()))
        obs = MapObservation(0, 1, ContentId(7), (ContentId(8),), points)
        later = replace(obs, floor=2, free_travel_uses=3, boss_ids=(ContentId(9),),
                        nodes=(replace(points[0], visited=True, current=True, selectable=False), *points[1:]))
        graph = MapTopology.from_map(obs)
        self.assertEqual(graph, MapTopology.from_map(later))
        self.assertEqual(len(graph.nodes), 4)
        self.assertEqual(next(n for n in graph.nodes if n.node_id == points[0].node_id).successor_ids,
                         (points[1].node_id,))
        vocab = EntityVocabulary(("<pad>", "<unk>", "MAPNODE:Ancient", "MAPNODE:Monster", "MAPNODE:Boss", "CARD.ZAP"), {})
        model = ReverseDAGGNN.from_vocabulary(vocab)
        self.assertEqual(model.node_type_embedding.num_embeddings, 3)
        self.assertEqual(model(graph)[points[0].node_id].shape, (64,))

    def test_rejects_edges_that_do_not_follow_topological_layers(self) -> None:
        with self.assertRaisesRegex(ValueError, "必须位于更深层"):
            MapTopology((node(0, 1, 0, 1), node(1, 2, 1, 0)))
        with self.assertRaisesRegex(ValueError, "必须位于更深层"):
            MapTopology((node(0, 1, 0, 1),))

    def test_rollout_cache_reuses_maps_and_invalidates_after_training(self) -> None:
        model = encoder_with_known_weights()
        graph = MapTopology(FORK)
        cache = RolloutTopologyCache(model)
        with torch.inference_mode():
            cached = cache.get(graph, parameter_version=0)
            self.assertIs(cached, cache.get(MapTopology(FORK[::-1]), parameter_version=0))
        self.assertFalse(cached.values.requires_grad)
        altered = MapTopology((replace(FORK[0], successor_ids=(NodeId(13),)), *FORK[1:]))
        self.assertIsNot(cached, cache.get(altered, parameter_version=0))

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        fresh = model(graph)
        torch.testing.assert_close(fresh.values, cached.values)
        fresh[NodeId(10)].sum().backward()
        self.assertGreater(model.node_type_embedding.weight.grad[3].abs().sum().item(), 0)
        self.assertGreater(model.update.weight.grad.abs().sum().item(), 0)
        optimizer.step()

        updated = cache.get(graph, parameter_version=0)
        self.assertIsNot(cached, updated)
        self.assertFalse(torch.equal(updated.values, cached.values))
        torch.testing.assert_close(updated.values, model(graph).values)
        published = cache.get(graph, parameter_version=1)
        self.assertIsNot(updated, published)
        self.assertIs(published, cache.get(graph, parameter_version=1))

        state = model.state_dict()
        state["update.bias"] = state["update.bias"] + 1
        model.load_state_dict(state)
        reloaded = cache.get(graph, parameter_version=1)
        self.assertIsNot(published, reloaded)
        torch.testing.assert_close(reloaded.values, model(graph).values)


if __name__ == "__main__":
    unittest.main()

"""实体模型的候选掩码、引用、路径和参数隔离检查。无需启动引擎。"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, Obs, TokenKind, Zone
from sts2env.protocol import CAND_FEATS, FORMAT_VERSION, HEADER_INTS, TOK_FEATS, TOK_PRIV, MapPathData
from sts2rl.entity_models import CombatModel, ResourceModel, StrategicPath, collate_entity_observations
from sts2rl.features import Ragged, collate_ragged
from sts2rl.infer import decode_ragged, encode_ragged
from sts2rl.model import ModelConfig, PolicyValueNet


def combat_frame() -> Obs:
    entities = np.array([
        [TokenKind.GLOBAL, 20, Zone.NONE, -1, 21],
        [TokenKind.CARD, 22, Zone.HAND, -1, 0],
        [TokenKind.CREATURE, 23, Zone.ENEMY, -1, 0],
        [TokenKind.CREATURE, 23, Zone.ENEMY, -1, 0],
        [TokenKind.MOVE, 24, Zone.ENEMY, 2, 0],
    ], dtype=np.int32)
    numbers = np.zeros((len(entities), TOK_FEATS), dtype=np.float32)
    numbers[4, :2] = [8, 2]
    candidates = np.array([
        [ActionKind.PLAY_CARD, 1, 2, 0, 0],
        [ActionKind.PLAY_CARD, 1, 3, 0, 0],
        [ActionKind.END_TURN, -1, -1, 0, 0],
    ], dtype=np.int32)
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[:4] = [FORMAT_VERSION, DecisionKind.COMBAT, len(entities), len(candidates)]
    return Obs(header, entities, numbers, np.zeros((len(entities), TOK_PRIV), dtype=np.float32),
               candidates, np.zeros((len(candidates), CAND_FEATS), dtype=np.float32))


def with_candidates(obs: Obs, selection: slice) -> Obs:
    header = obs.header.copy()
    candidates = obs.cand_ints[selection]
    header[3] = len(candidates)
    return replace(obs, header=header, cand_ints=candidates, cand_feats=obs.cand_feats[selection])


class EntityModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.combat = CombatModel().eval()
        cls.resource = ResourceModel().eval()

    @torch.no_grad()
    def test_complete_paths_reach_learning_and_inference_as_ordered_types(self) -> None:
        obs = combat_frame()
        header = obs.header.copy()
        header[1] = DecisionKind.MAP
        candidates = np.tile([ActionKind.MAP_MOVE, 1, -1, 0, 0], (3, 1)).astype(np.int32)
        paths = MapPathData(np.full(3, 4, np.int32),
                            np.array([[1047, 1048, 1049, 1045, 0], [1047, 1049, 1048, 1045, 0],
                                      [1047, 1048, 1049, 1045, 0]], np.int32),
                            ((1, 2, 3, 9), (1, 3, 2, 9), (1, 4, 5, 9)), 3, 0, 0)
        route = replace(obs, header=header, cand_ints=candidates,
                        cand_feats=np.zeros_like(obs.cand_feats), map_paths=paths)

        batch = collate_entity_observations([route, obs])
        for entity_model in (self.combat, self.resource):
            first, swapped, different_debug_ids = entity_model(batch).policy_logits[0]
            self.assertNotEqual(first.item(), swapped.item())
            torch.testing.assert_close(first, different_debug_ids)

        data = Ragged.concat([Ragged.from_obs([obs]), Ragged.from_obs([route])]).select(np.array([1, 0]))
        payload = b"".join(p if isinstance(p, bytes) else p.tobytes() for p in encode_ragged(data))
        decoded = decode_ragged(payload)
        np.testing.assert_array_equal(decoded.path_types[:3], paths.model_types)
        assert not decoded.path_types[3:].any()
        net = PolicyValueNet(ModelConfig(d=32, layers=1, macro_attend=True)).eval()
        batch = collate_ragged(decoded).to("cpu")
        logits, value = net(batch)
        torch.testing.assert_close((logits, value), net.forward_infer(batch))
        first, swapped, different_debug_ids = logits[0]
        self.assertNotEqual(first.item(), swapped.item())
        torch.testing.assert_close(first, different_debug_ids)

        short_net = PolicyValueNet(ModelConfig(d=32, layers=1, strategic_path_length=3, macro_attend=True)).eval()
        with self.assertRaisesRegex(ValueError, "战略路径上限 3"):
            short_net(batch)

    @torch.no_grad()
    def test_dynamic_candidate_distribution_including_terminal_frames(self) -> None:
        obs = combat_frame()
        one = with_candidates(obs, slice(-1, None))
        terminal = with_candidates(obs, slice(0, 0))
        batch = collate_entity_observations([obs, one, terminal])
        for model in (self.combat, self.resource):
            result = model(batch)
            self.assertEqual(result.policy_logits.shape, (3, 3))
            self.assertTrue(torch.isneginf(result.policy_logits[~batch.candidate_mask]).all())
            self.assertTrue((result.action_distribution[~batch.candidate_mask] == 0).all())
            torch.testing.assert_close(result.action_distribution.sum(dim=1), torch.tensor([1., 1., 0.]))
            self.assertTrue(batch.candidate_mask[0, result.sampled_action[0]])
            self.assertEqual(result.sampled_action[1:].tolist(), [0, -1])
            self.assertEqual(result.entropy[1:].tolist(), [0., 0.])
            chosen = result.action_distribution[0, result.sampled_action[0]]
            torch.testing.assert_close(result.action_log_prob, torch.stack((chosen.log(), chosen.new_zeros(()), chosen.new_zeros(()))))
            torch.testing.assert_close(result.state_value, result.state_value[0].expand(3))
            empty = model(collate_entity_observations([terminal]))
            self.assertEqual(empty.action_distribution.shape, (1, 0))
            self.assertEqual(empty.sampled_action.item(), -1)

    @torch.no_grad()
    def test_entity_reordering_preserves_reference_based_scores(self) -> None:
        obs = combat_frame()
        order = np.array([3, 1, 4, 0, 2])
        inverse = np.argsort(order)
        entities = obs.tok_ints[order]
        owner = entities[:, 3]
        owner[owner >= 0] = inverse[owner[owner >= 0]]
        candidates = obs.cand_ints.copy()
        refs = candidates[:, 1:3]
        refs[refs >= 0] = inverse[refs[refs >= 0]]
        changed = replace(obs, tok_ints=entities, tok_feats=obs.tok_feats[order], cand_ints=candidates,
                          tok_priv=np.ones_like(obs.tok_priv), extra={"snapshot": "private"})
        reversed_candidates = with_candidates(changed, slice(None, None, -1))

        for model in (self.combat, self.resource):
            result = model(collate_entity_observations([obs, changed, reversed_candidates]))
            self.assertNotEqual(result.policy_logits[0, 0].item(), result.policy_logits[0, 1].item())
            torch.testing.assert_close(result.policy_logits[0], result.policy_logits[1])
            torch.testing.assert_close(result.policy_logits[0], result.policy_logits[2].flip(0))
            torch.testing.assert_close(result.state_value, result.state_value[0].expand(3))

    def test_path_mask_and_parameter_independence(self) -> None:
        combat_storage = {p.data_ptr() for p in self.combat.parameters()}
        resource_storage = {p.data_ptr() for p in self.resource.parameters()}
        self.assertTrue(combat_storage.isdisjoint(resource_storage))
        batch = collate_entity_observations([combat_frame()])

        for model in (self.combat, self.resource):
            shape = (1, model.config.strategic_path_length)
            ids = torch.full(shape, -1, dtype=torch.long)
            mask = torch.zeros(shape, dtype=torch.bool)
            with torch.no_grad():
                absent, masked = model(batch), model(batch, StrategicPath(ids, mask))
                torch.testing.assert_close(absent.policy_logits, masked.policy_logits)
                torch.testing.assert_close(absent.state_value, masked.state_value)
                ids[0, :2] = torch.tensor([25, 26])
                mask[0, :2] = True
                forward = model(batch, StrategicPath(ids, mask))
                ids[0, :2] = ids[0, :2].flip(0)
                backward = model(batch, StrategicPath(ids, mask))
                self.assertFalse(torch.allclose(forward.policy_logits, backward.policy_logits))

        output = self.combat(batch, StrategicPath(ids, mask))
        (output.state_value - output.action_log_prob - output.entropy).sum().backward()
        for param in self.combat.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertTrue(all(p.grad is None for p in self.resource.parameters()))


if __name__ == "__main__":
    unittest.main()

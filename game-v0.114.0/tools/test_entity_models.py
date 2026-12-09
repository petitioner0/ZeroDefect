"""实体模型的候选掩码、引用、路径和参数隔离检查。无需启动引擎。"""
from dataclasses import asdict, replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, Obs, TokenKind, Zone
from sts2env.protocol import CAND_FEATS, FORMAT_VERSION, HEADER_INTS, TOK_FEATS, TOK_PRIV, MapPathData
from sts2rl.entity_models import (CombatModel, CombatModelConfig, ResourceModel, ResourceModelConfig, StrategicPath,
                                  collate_combat_observations, collate_entity_observations)
from sts2rl.features import Ragged, collate_ragged
from sts2rl.infer import decode_ragged, encode_ragged
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.policy_observation import CombatObservation, ResourceObservation, _IDS, _TINKER_TYPES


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


def resource_frame() -> Obs:
    obs = combat_frame()
    entities = np.vstack((obs.tok_ints, np.array([
        [TokenKind.OPTION, 25, Zone.OFFER, -1, 0],
        [TokenKind.OPTION, 25, Zone.OFFER, -1, 0],
        [TokenKind.EVENT_PARAMETER, 26, Zone.OFFER, 5, 0],
        [TokenKind.CARD, 22, Zone.DECK, -1, 0],
    ], dtype=np.int32)))
    numbers = np.pad(obs.tok_feats, ((0, 4), (0, 0)))
    numbers[7, 0] = 10
    candidates = np.array([[ActionKind.EVENT_OPTION, 5, -1, 0, 0],
                           [ActionKind.EVENT_OPTION, 6, 8, 0, 0],
                           [ActionKind.LEAVE, -1, -1, 0, 0]], dtype=np.int32)
    header = obs.header.copy()
    header[1:3] = [DecisionKind.EVENT, len(entities)]
    return replace(obs, header=header, tok_ints=entities, tok_feats=numbers, cand_ints=candidates)


class EntityModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.combat = CombatModel().eval()
        cls.resource = ResourceModel().eval()

    @torch.no_grad()
    def test_combat_player_state_uses_permanent_deck_and_expected_scaling(self) -> None:
        obs = combat_frame()
        header = obs.header.copy()
        header[2] += 2
        header[8:10] = (24, 60)
        entities = np.vstack((obs.tok_ints, [[TokenKind.CARD, 22, Zone.DECK, -1, 0]] * 2)).astype(np.int32)
        numbers = np.pad(obs.tok_feats, ((0, 2), (0, 0)))
        numbers[1, 3] = 1  # The combat pile copy does not count towards permanent upgrades.
        numbers[-1, 3] = 2
        obs = replace(obs, header=header, tok_ints=entities, tok_feats=numbers,
                      tok_priv=np.zeros((len(entities), TOK_PRIV), dtype=np.float32))
        direct = collate_entity_observations([obs])
        reference = collate_combat_observations([CombatObservation.from_frame(obs)])
        torch.testing.assert_close(direct.state.numbers["state"][1], reference.state.numbers["state"][1])
        torch.testing.assert_close(direct.state.numbers["state"][1][0, 3:], torch.tensor([.4, 36., 2., 1.]))
        model = CombatModel(CombatModelConfig(**asdict(self.combat.config))).eval()
        projection_inputs = []
        hook = model.encoder.projections["state"].register_forward_pre_hook(
            lambda _module, args: projection_inputs.append(args[0].detach()))
        try:
            model.score(direct)
        finally:
            hook.remove()
        expected = torch.cat((torch.tensor([.4]), torch.tensor([36., 2., 1.]).log1p()))
        torch.testing.assert_close(projection_inputs[0][0, 3:], expected)
        self.assertEqual(self.combat.encoder.projections["state"].in_features, 3)
        self.combat.score(direct)

    def test_combat_arrays_match_reference_tokens_and_candidate_rows(self) -> None:
        obs = combat_frame()
        entities = np.array([
            [TokenKind.GLOBAL, _IDS["CHARACTER.DEFECT"], Zone.NONE, -1, 3],
            [TokenKind.CREATURE, 23, Zone.ALLY, -1, 0],
            [TokenKind.CREATURE, 23, Zone.ENEMY, -1, 0],
            [TokenKind.POWER, _IDS["POWER.IMPALED_POWER"], Zone.ENEMY, 2, 0],
            [TokenKind.MOVE, 24, Zone.ENEMY, 2, 0],
            [TokenKind.MOVE, 25, Zone.ENEMY, 2, 0],
            [TokenKind.ORB, 26, Zone.ALLY, 1, 0],
            [TokenKind.CARD, _IDS["CARD.CLAW"], Zone.DRAW, -1, 27],
            [TokenKind.POWER, min(_TINKER_TYPES), Zone.DRAW, 7, 28],
            [TokenKind.POWER, 29, Zone.DRAW, 7, 0],
            [TokenKind.RELIC, 30, Zone.ALLY, 0, 0],
            [TokenKind.POTION, 31, Zone.ALLY, 0, 0],
            [TokenKind.CARD, 22, Zone.OFFER, -1, 0],
            [TokenKind.SELECT_PROMPT, 32, Zone.NONE, -1, 33],
            [TokenKind.POWER, 34, Zone.NONE, 13, 0],
            [TokenKind.SELECTED_CARD, 22, Zone.OFFER, -1, 0],
            [TokenKind.MAP_NODE, 35, Zone.NONE, -1, 0],
        ], dtype=np.int32)
        numbers = np.arange(len(entities) * TOK_FEATS, dtype=np.float32).reshape(len(entities), TOK_FEATS) / 17
        numbers[4, 1] = 0
        numbers[3, 8] = 1
        candidates = np.array([[ActionKind.SELECT_CARD, 12, -1, 0, 0],
                               [ActionKind.SELECT_CARD, 7, -1, 0, 0]], dtype=np.int32)
        header = obs.header.copy()
        header[1:4] = (DecisionKind.CARD_SELECT, len(entities), len(candidates))
        header[11], header[16], header[17] = 1, 36, 37
        select = replace(obs, header=header, tok_ints=entities, tok_feats=numbers, cand_ints=candidates,
                         tok_priv=np.zeros((len(entities), TOK_PRIV), np.float32),
                         cand_feats=np.zeros((len(candidates), CAND_FEATS), np.float32))
        frames = [obs, select, with_candidates(select, slice(0, 0))]
        paths = [(7,), (9, 8, 7), ()]
        reference = collate_combat_observations([CombatObservation.from_frame(o, p) for o, p in zip(frames, paths)])
        direct = collate_entity_observations(frames, paths=paths)
        torch.testing.assert_close(asdict(direct), asdict(reference), rtol=0, atol=0)

        outside = obs.cand_ints.copy()
        outside[0, 1] = len(obs.tok_ints)
        with self.assertRaises(KeyError):
            collate_entity_observations([replace(obs, cand_ints=outside), obs])

    @torch.no_grad()
    def test_legacy_monolithic_policy_still_encodes_format_31_paths(self) -> None:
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

        with self.assertRaisesRegex(ValueError, "Resource"):
            collate_entity_observations([route])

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
        for model, obs in ((self.combat, combat_frame()), (self.resource, resource_frame())):
            one = with_candidates(obs, slice(-1, None))
            terminal = with_candidates(obs, slice(0, 0))
            batch = collate_entity_observations([obs, one, terminal])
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

        result = self.combat(collate_entity_observations([obs, changed, reversed_candidates]))
        self.assertNotEqual(result.policy_logits[0, 0].item(), result.policy_logits[0, 1].item())
        torch.testing.assert_close(result.policy_logits[0], result.policy_logits[1])
        torch.testing.assert_close(result.policy_logits[0], result.policy_logits[2].flip(0))
        torch.testing.assert_close(result.state_value, result.state_value[0].expand(3))

    def test_role_observations_filter_and_resolve_references(self) -> None:
        combat = CombatObservation.from_frame(combat_frame(), (29, 30))
        self.assertEqual([entity.distance for entity in combat.strategic_path], [0, 1])
        self.assertEqual([entity.kind for entity in combat.battle], ["card", "creature", "attack_intent", "creature"])
        obs = resource_frame()
        role = ResourceObservation.from_frame(obs)
        self.assertEqual([entity.kind for entity in role.page], ["event_option", "event_option", "event_parameter"])
        self.assertEqual(role.actions[1].target, 8)
        changed = obs.tok_feats.copy()
        changed[1:5] = 100
        batch = collate_entity_observations([obs, replace(obs, tok_feats=changed)])
        self.assertNotEqual(batch.source[0, 0].item(), batch.source[0, 1].item())
        self.assertEqual(batch.target[0, 1].item(), 2)
        with torch.inference_mode():
            logits, value = self.resource.score(batch)
            torch.testing.assert_close(logits[0], logits[1])
            torch.testing.assert_close(value[0], value[1])
            with self.assertRaisesRegex(TypeError, "CombatBatch"):
                self.combat.score(batch)
        logit_grad, _ = self.resource.score(batch)
        torch.testing.assert_close(logits, logit_grad)

    def test_resource_actions_reference_whole_bundle_and_shared_cell(self) -> None:
        obs = combat_frame()
        entities = np.array([[TokenKind.GLOBAL, 20, Zone.NONE, -1, 0],
                             [TokenKind.CARD, 22, Zone.PACK1, -1, 0],
                             [TokenKind.CARD, 23, Zone.PACK1, -1, 0],
                             [TokenKind.CARD, 22, Zone.PACK2, -1, 0]], dtype=np.int32)
        candidates = np.array([[ActionKind.PICK_BUNDLE, 1, -1, 0, 0],
                               [ActionKind.PICK_BUNDLE, 3, -1, 0, 0]], dtype=np.int32)
        numbers = np.zeros((4, TOK_FEATS), dtype=np.float32)
        features = np.zeros((2, CAND_FEATS), dtype=np.float32)
        features[1, 0] = 1
        header = obs.header.copy()
        header[1:4] = [DecisionKind.BUNDLE, 4, 2]
        bundles = replace(obs, header=header, tok_ints=entities, tok_feats=numbers,
                          cand_ints=candidates, cand_feats=features)
        batch = collate_entity_observations([bundles])
        self.assertEqual(batch.state.relations[:, 2].tolist(),
                         [batch.source[0, 0].item()] * 2 + [batch.source[0, 1].item()])

        header = header.copy()
        header[1:3] = [DecisionKind.MINIGAME, 1]
        candidates = np.tile([ActionKind.MINIGAME_CELL, -1, -1, 0, 0], (2, 1)).astype(np.int32)
        features = np.zeros_like(features)
        features[:, :2] = [1, 2]
        features[1, 2] = 1
        sphere = replace(obs, header=header, tok_ints=entities[:1], tok_feats=numbers[:1],
                         cand_ints=candidates, cand_feats=features)
        batch = collate_entity_observations([sphere])
        self.assertEqual(batch.source.tolist(), [[1, 1]])
        self.assertEqual(batch.tool_ids.tolist(), [0, 1])
        with torch.inference_mode():
            logits, _ = self.resource.score(batch)
        self.assertFalse(torch.allclose(logits[0, 0], logits[0, 1]))

    def test_resource_initial_skip_and_health_deck_features(self) -> None:
        model = ResourceModel(ResourceModelConfig(**asdict(self.resource.config))).eval()
        obs = resource_frame()
        entities = np.array([[TokenKind.GLOBAL, 20, Zone.NONE, -1, 0],
                             *[[TokenKind.CARD, 22, Zone.DECK, -1, 0]] * 2,
                             *[[TokenKind.CARD, 23, Zone.OFFER, -1, 0]] * 3], dtype=np.int32)
        numbers = np.zeros((len(entities), TOK_FEATS), dtype=np.float32)
        numbers[1, 3] = 2
        numbers[3, 3] = 1
        actions = np.array([[ActionKind.PICK_CARD_REWARD, i, -1, 0, 0] for i in (3, 4, 5)] +
                           [[ActionKind.CARD_REWARD_ALT, -1, -1, _IDS["ALT:SKIP"], 0]], dtype=np.int32)
        header = obs.header.copy()
        header[1:4] = [DecisionKind.CARD_REWARD, len(entities), len(actions)]
        header[8:10] = [40, 80]
        obs = replace(obs, header=header, tok_ints=entities, tok_feats=numbers, cand_ints=actions,
                      cand_feats=np.zeros((len(actions), CAND_FEATS), dtype=np.float32))
        batch = collate_entity_observations([obs])
        inputs = []
        with model.encoder.projections["state"].register_forward_pre_hook(lambda _, values: inputs.append(values[0])):
            output = model(batch, action_index=torch.tensor([3]))
        torch.testing.assert_close(inputs[0][0, 6:], torch.tensor([.5, np.log1p(40), np.log1p(2), np.log1p(1)]).float())
        torch.testing.assert_close(output.action_distribution[0], torch.tensor([1 / 6, 1 / 6, 1 / 6, .5]))
        (-output.action_log_prob.sum()).backward()
        self.assertNotEqual(model.initial_logit_weights.grad[0].item(), 0)

    def test_resource_initial_shop_balances_only_legal_purchase_groups(self) -> None:
        model = ResourceModel(ResourceModelConfig(**asdict(self.resource.config))).eval()
        obs = resource_frame()
        entities = np.array([[TokenKind.GLOBAL, 20, Zone.NONE, -1, 0],
                             *[[TokenKind.CARD, 22, Zone.OFFER, -1, 0]] * 4,
                             *[[TokenKind.POTION, 24, Zone.OFFER, -1, 0]] * 2,
                             [TokenKind.RELIC, 25, Zone.OFFER, -1, 0],
                             [TokenKind.OPTION, _IDS["SHOP:CARD_REMOVAL"], Zone.OFFER, -1, 0]], dtype=np.int32)
        actions = np.array([[ActionKind.BUY, i, -1, 0, 0] for i in (1, 2, 3, 5, 6, 7, 8)] +
                           [[ActionKind.LEAVE, -1, -1, 0, 0]], dtype=np.int32)
        header = obs.header.copy()
        header[1:4] = [DecisionKind.SHOP, len(entities), len(actions)]
        obs = replace(obs, header=header, tok_ints=entities, cand_ints=actions,
                      tok_feats=np.zeros((len(entities), TOK_FEATS), dtype=np.float32),
                      cand_feats=np.zeros((len(actions), CAND_FEATS), dtype=np.float32))
        batch = collate_entity_observations([obs, with_candidates(obs, slice(3, None))])
        output = model(batch, action_index=torch.tensor([0, 0]))
        torch.testing.assert_close(output.action_distribution[0], torch.tensor([1/15]*3 + [.1]*2 + [.2]*3))
        torch.testing.assert_close(output.action_distribution[1], torch.tensor([.125, .125, .25, .25, .25, 0, 0, 0]))
        (-output.action_log_prob.sum()).backward()
        self.assertNotEqual(model.initial_logit_weights.grad[1].item(), 0)

    def test_path_mask_and_parameter_independence(self) -> None:
        combat_storage = {p.data_ptr() for p in self.combat.parameters()}
        resource_storage = {p.data_ptr() for p in self.resource.parameters()}
        self.assertTrue(combat_storage.isdisjoint(resource_storage))
        for model, obs in ((self.combat, combat_frame()), (self.resource, resource_frame())):
            batch = collate_entity_observations([obs])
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
                embedded = model(collate_entity_observations([obs], paths=[(25, 26)]))
                torch.testing.assert_close(forward.policy_logits, embedded.policy_logits)
                ids[0, :2] = ids[0, :2].flip(0)
                backward = model(batch, StrategicPath(ids, mask))
                self.assertFalse(torch.allclose(forward.policy_logits, backward.policy_logits))

        batch = collate_entity_observations([combat_frame()], paths=[(25, 26)])
        output = self.combat(batch)
        (output.state_value - output.action_log_prob - output.entropy).sum().backward()
        for param in (self.combat.encoder.content_embedding.weight, self.combat.encoder.path_positions.weight,
                      self.combat.encoder.projections["attack_intent"].weight, self.combat.encoder.owner_bias):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertTrue(all(p.grad is None for p in self.resource.parameters()))


if __name__ == "__main__":
    unittest.main()

"""用真实的 C# 引擎验证单环境与异步并行环境，无需训练权重。"""

import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, EngineError, Obs, Sts2Env, TokenKind, VecEnv, Zone
from sts2env.protocol import FORMAT_VERSION
from sts2rl.catalog import Catalog


def check_obs(obs: Obs, vocab_size: int) -> None:
    assert not obs.done and not obs.stuck and obs.num_actions > 0, obs
    assert obs.tok_ints.shape[0] == obs.header[2] > 0
    assert obs.cand_ints.shape[0] == obs.cand_feats.shape[0] == len(obs.labels) == obs.num_actions
    assert all(0 <= value < vocab_size for value in obs.tok_ints[:, 1])
    assert all(0 <= value < vocab_size for value in obs.tok_ints[:, 4])
    assert all(0 <= value < vocab_size for value in obs.cand_ints[:, 3])
    if obs.format_version == FORMAT_VERSION:
        assert not obs.tok_priv.any() and not obs.cand_feats[:, 3:].any()
        assert not np.isin(obs.tok_ints[:, 0], [TokenKind.ROUTE_SUMMARY, TokenKind.ENCOUNTER_POOL,
                                              TokenKind.FUTURE_CONTENT, TokenKind.ORACLE]).any()
        assert ((obs.cand_ints[:, 1:3] >= -1) & (obs.cand_ints[:, 1:3] < obs.header[2])).all()


def check_public_combat(env: Sts2Env, obs: Obs) -> None:
    combat = obs.combat
    assert combat and combat.energy > 0 and combat.max_energy >= combat.energy
    assert len(combat.cards_in(Zone.HAND)) == 5
    assert any(creature.entity.zone == Zone.ENEMY for creature in combat.creatures)
    assert combat.intents and all(intent.entity.owner is not None for intent in combat.intents)
    playable = [action for action in obs.actions if action.kind == ActionKind.PLAY_CARD]
    by_content = {}
    for action in playable:
        source = obs.entity(action.source)
        assert source.zone == Zone.HAND
        by_content.setdefault(source.content_id, set()).add(source.instance_id)
    assert any(len(instances) > 1 for instances in by_content.values())

    assert len(combat.cards_in(Zone.DRAW)) > 1
    env.snapshot()
    for seed in (9494, 8080):
        reseeded = env.restore(reseed=seed, keep_top=True)
        for field in ("tok_ints", "tok_feats", "cand_ints", "cand_feats"):
            np.testing.assert_array_equal(getattr(obs, field), getattr(reseeded, field))
        assert reseeded.labels == obs.labels
    env.drop()

    after = env.step(playable[0].action_index)
    assert after.steps == obs.steps + 1
    print("combat: duplicate cards have distinct instances, hidden RNG/draw reseeds preserve public rows")


def check_known_draw_top(env: Sts2Env, rebound_id: int, defend_id: int) -> None:
    spec = {"character": "DEFECT", "seed": "ZDDRAWTOP", "encounter": "weak",
            "deck": [{"id": "REBOUND"}] + [{"id": "DEFEND_DEFECT"}] * 5}
    combat = env.reset_combat(spec)
    for content in (rebound_id, defend_id):
        action = next(a for a in combat.actions if a.kind == ActionKind.PLAY_CARD
                      and combat.entity(a.source).content_id == content)
        combat = env.step(action.action_index)
    known = [c for c in combat.combat.cards_in(Zone.DRAW) if c.known_draw_position is not None]
    assert [(c.entity.content_id, c.known_draw_position) for c in known] == [(defend_id, 1)]
    print("combat: explicitly known draw position survives observation")


def check_draw_selection(env: Sts2Env, secret_id: int) -> None:
    deck = ["SECRET_TECHNIQUE"] * 4 + ["ZAP", "DUALCAST", "DEFEND_DEFECT", "CHARGE_BATTERY", "HOLOGRAM", "DEFEND_DEFECT"]
    obs = env.reset_combat({"character": "DEFECT", "seed": "ZDSELECTION", "encounter": "weak",
                            "deck": [{"id": card} for card in deck]})
    action = next(a for a in obs.actions if a.kind == ActionKind.PLAY_CARD and obs.entity(a.source).content_id == secret_id)
    env.snapshot()
    first = env.restore(reseed=830, first=action.action_index)
    second = env.restore(reseed=42, first=action.action_index)
    assert first.decision == second.decision == DecisionKind.CARD_SELECT
    np.testing.assert_array_equal(first.cand_ints, second.cand_ints)
    assert first.labels == second.labels
    env.drop()
    print("card selection: candidates from the draw pile preserve their public order")


def main() -> None:
    with Sts2Env(labels=True, log=sys.stderr) as env:
        catalog = Catalog()
        vocab = env.vocab()
        entities = env.entity_vocabulary()
        assert catalog.version == "v0.114.0"
        assert len(vocab) == catalog.vocab_size and vocab[:2] == ["<pad>", "<unk>"]
        assert vocab == catalog.vocab
        assert tuple(vocab) == entities.keys
        assert entities.id_for("CARD.TWIN_SHOT") == entities.id_for("CARD.RAPID_SHOT") != entities.UNKNOWN

        run = env.reset_run("DEFECT", 0, "ZDSMOKE")
        check_obs(run, len(vocab))
        assert run.format_version == FORMAT_VERSION and run.decision == DecisionKind.EVENT and run.combat is None
        assert run.resources.hp == run.hp and len(run.resources.deck) > 0
        after = env.step(run.actions[0].action_index)
        check_obs(after, len(vocab))
        assert after.steps == run.steps + 1
        assert after.decision == DecisionKind.MAP and after.map.nodes
        coords = {n.coord for n in after.map.nodes}
        assert any(n.children for n in after.map.nodes)
        assert all(set(n.children) <= coords for n in after.map.nodes)
        assert {n.entity.instance_id for n in after.map.nodes if n.selectable} == {
            a.source for a in after.actions if a.kind == ActionKind.MAP_MOVE
        }
        env.snapshot()
        assert env.restore().actions == after.actions
        assert after.map_paths is None and after.map.boss_node_id in {n.node_id for n in after.map.nodes}
        route = next(action for action in reversed(after.actions) if action.kind == ActionKind.MAP_MOVE)
        node_id = next(node.node_id for node in after.map.nodes if node.entity.instance_id == route.source)
        by_index = env.step(route.action_index)
        env.restore()
        by_node = env.step_map_node(node_id)
        assert by_node.steps == after.steps + 1 and by_node.decision == by_index.decision
        assert any(node.current and node.node_id == node_id for node in by_node.map.nodes)
        for field in ("tok_ints", "tok_feats", "cand_ints", "cand_feats"):
            np.testing.assert_array_equal(getattr(by_node, field), getattr(by_index, field))
        env.drop()
        print(f"run: {run.decision.name} ({run.num_actions} actions) -> {after.decision.name}")

        env.reset_run("DEFECT", 0, "ZDSMOKE", map_path_max_length=1)
        try:
            env.step(0)
        except EngineError as error:
            assert "map_path_max_length=1" in str(error)
        else:
            raise AssertionError("预期超长路径报错")

        combat = env.reset_combat({"character": "DEFECT", "seed": "ZDSMOKE", "encounter": "weak"})
        check_obs(combat, len(vocab))
        assert combat.decision == DecisionKind.COMBAT and combat.in_combat
        assert combat.format_version == FORMAT_VERSION
        check_public_combat(env, combat)
        check_known_draw_top(env, entities.id_for("CARD.REBOUND"), entities.id_for("CARD.DEFEND_DEFECT"))
        check_draw_selection(env, entities.id_for("CARD.SECRET_TECHNIQUE"))

    with VecEnv(2, labels=True) as env:
        request = {"op": "reset", "mode": "run", "ascension": 0, "character": "IRONCLAD", "seed": "ZDASYNC0"}
        env.send(0, dict(request, privileged=True, future_content=True, oracle=True, route_summary=True))
        env.send(1, dict(request, obs_format=29))
        start = results(env)
        for i, obs in start.items():
            check_obs(obs, len(vocab))
            assert obs.format_version == (FORMAT_VERSION if i == 0 else 29)
            env.send_step(i, obs.num_actions if i == 0 else 0)
        assert start[0].labels == start[1].labels
        stepped = results(env, error_index=0)
        check_obs(stepped[1], len(vocab))
        assert stepped[1].steps == start[1].steps + 1
        env.send_step(0, 0)
        recovered = results(env)[0]
        check_obs(recovered, len(vocab))
        assert recovered.steps == start[0].steps + 1
        assert list(dict.fromkeys(recovered.labels)) == stepped[1].labels
        print("async: public and legacy formats preserve next-node order and recover from an invalid action")


def results(env: VecEnv, error_index: int | None = None) -> dict[int, Obs]:
    out = {}
    deadline = monotonic() + 30
    while env.pending:
        ready = env.recv_ready(timeout=max(0, deadline - monotonic()))
        if not ready:
            raise TimeoutError(f"等待引擎响应超时：{env.pending}")
        for i, response in ready:
            if i == error_index:
                assert isinstance(response, EngineError), response
            elif isinstance(response, EngineError):
                raise response
            else:
                out[i] = response
    return out


if __name__ == "__main__":
    main()

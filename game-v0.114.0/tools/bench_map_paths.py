"""验证实际地图的完整路径并统计压缩量和 C# 枚举时间。"""

import argparse
from functools import cache
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, EngineError, MapPathStats, Obs, VecEnv
from sts2env.protocol import FORMAT_MAP_PATHS


def check_map(obs: Obs) -> tuple[MapPathStats, int, int]:
    graph = obs.map
    stats = graph.path_stats
    assert stats is not None
    nodes = {node.node_id: node for node in graph.nodes}
    assert len(nodes) == len(graph.nodes)
    boss = max(nodes, key=lambda i: nodes[i].layer)
    assert not nodes[boss].successor_ids
    current = next((node for node in graph.nodes if node.current), None)
    destinations = tuple(node for node in graph.nodes if node.selectable)
    assert destinations
    edges = {node.node_id: {child: 0 for child in node.successor_ids} for node in graph.nodes}
    for node in graph.nodes:
        if graph.free_travel_uses:
            edges[node.node_id].update({child: 1 for child in graph.free_travel_successor_ids(node)})
        assert all(nodes[child].layer == node.layer + 1 for child in edges[node.node_id])
    legal_next = set(edges[current.node_id]) if current is not None else {min(nodes)}
    assert {node.node_id for node in destinations} == legal_next

    @cache
    def suffixes(node_id, remaining):
        node = nodes[node_id]
        if node_id == boss:
            return {(node.node_type_id,): (1, (node_id,))}
        found = {}
        for child, cost in edges[node_id].items():
            if cost > remaining:
                continue
            for types, (count, path) in suffixes(child, remaining - cost).items():
                key = (node.node_type_id,) + types
                route = (node_id,) + path
                previous_count, previous_route = found.get(key, (0, route))
                found[key] = (previous_count + count, min(route, previous_route))
        return found

    expected = {}
    raw_count = 0
    for node in destinations:
        cost = 0 if current is None else edges[current.node_id][node.node_id]
        for types, (count, route) in suffixes(node.node_id, graph.free_travel_uses - cost).items():
            expected[(node.node_id, types)] = route
            raw_count += count

    actual = {}
    order = []
    for action in obs.actions:
        if action.kind != ActionKind.MAP_MOVE:
            assert action.path is None
            continue
        path = action.path
        assert path is not None
        assert action.source == nodes[path.next_node_id].entity.instance_id
        assert len(path.node_type_ids) == len(path.valid_mask) == stats.max_length
        assert path.valid_mask == (True,) * path.length + (False,) * (stats.max_length - path.length)
        assert not any(path.node_type_ids[path.length:])
        route = path.representative_node_ids
        assert len(route) == path.length and route[0] == path.next_node_id and route[-1] == boss
        first_layer = nodes[route[0]].layer if current is None else current.layer + 1
        assert [nodes[node_id].layer for node_id in route] == list(range(first_layer, first_layer + path.length))
        key = (path.next_node_id, path.node_type_ids[:path.length])
        assert key not in actual
        actual[key] = route
        order.append(route)

    assert raw_count == stats.raw_count
    assert actual == expected and len(actual) == stats.compressed_count
    assert order == sorted(order)
    type_sequences = {types for _, types in expected}
    return stats, max(map(len, order)), len(type_sequences)


def request(env: VecEnv, **command) -> Obs:
    env.send(0, command)
    ready = env.recv_ready(timeout=30)
    if not ready:
        raise TimeoutError(command["op"])
    _, response = ready[0]
    if isinstance(response, EngineError):
        raise response
    return response


def walk_act(env: VecEnv, ascension: int, seed: str, act: int, player: str, *, boots: bool = False,
             observe_map=None, obs_format=FORMAT_MAP_PATHS):
    rng = Random(seed)
    reset = dict(op="reset", mode="run", character="DEFECT", ascension=ascension, seed=seed,
                 obs_format=obs_format, map_moves_only=True)
    if act:
        reset["act_start"] = {"act": act, "player": player}
    obs = request(env, **reset)
    remaining = 3
    for _ in range(180):
        if obs.done or obs.act != act:
            return
        if obs.stuck:
            raise RuntimeError(f"{seed} 卡在第 {obs.act + 1} 幕第 {obs.floor} 层")
        if obs.decision == DecisionKind.COMBAT:
            try:
                obs = request(env, op="resolve", hp=obs.max_hp)
            except EngineError as error:
                if "resolve 杀了 8 轮敌人，战斗仍未结束" not in str(error):
                    raise
                print(f"{seed}: resolve stopped at floor {obs.floor}", file=sys.stderr)
                return
            continue
        if obs.decision == DecisionKind.MAP:
            graph = obs.map
            if obs_format == FORMAT_MAP_PATHS:
                stats, longest, type_only = check_map(obs)
                yield type_only, stats, longest, bool(graph.free_travel_uses)
                next_id = rng.choice(obs.map_paths.next_node_ids)
            else:
                next_id = observe_map(obs)
            if boots:
                assert graph.free_travel_uses == remaining
                if remaining == 0:
                    return
                current = next((node for node in graph.nodes if node.current), None)
                extra = set(graph.free_travel_successor_ids(current)) if current is not None else set()
                if extra:
                    next_id = next(node.node_id for node in graph.nodes if node.selectable and node.node_id in extra)
                    remaining -= 1
            obs = request(env, op="step_map_node", node_id=next_id)
            assert any(node.current and node.node_id == next_id for node in obs.map.nodes) or obs.done
            continue
        preferred = (ActionKind.LEAVE, ActionKind.CARD_REWARD_ALT, ActionKind.CONFIRM_SELECTION)
        row = next((a.action_index for kind in preferred for a in obs.actions if a.kind == kind), 0)
        obs = request(env, op="step", action=row)
    raise RuntimeError(f"{seed} 超过基准的步数上限")


def report(label, samples):
    raw_total = sum(stats.raw_count for _, stats, _, _ in samples)
    compressed = sum(stats.compressed_count for _, stats, _, _ in samples)
    type_only = sum(count for count, _, _, _ in samples)
    micros = [stats.elapsed_microseconds for _, stats, _, _ in samples]
    print(f"{label}: frames={len(samples)}, raw={raw_total}, compressed={compressed}, "
          f"type_only={type_only}, preserved_by_next_node={compressed - type_only}, "
          f"reduction={1 - compressed / raw_total:.1%}, max_raw={max(s.raw_count for _, s, _, _ in samples)}, "
          f"max_compressed={max(s.compressed_count for _, s, _, _ in samples)}, "
          f"max_length={max(length for _, _, length, _ in samples)}, "
          f"free_travel_frames={sum(free for _, _, _, free in samples)}, "
          f"mean={np.mean(micros):.1f} us, p95={np.percentile(micros, 95):.1f} us, max={max(micros)} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-per-ascension", type=int, default=8)
    parser.add_argument("--winged-boots", action="store_true", help="另测携带飞靴的实际第二幕地图")
    args = parser.parse_args()
    if args.runs_per_ascension < 1:
        parser.error("--runs-per-ascension 必须大于 0")
    combined = []
    with VecEnv(1) as env:
        for ascension in (0, 10):
            request(env, op="reset", mode="run", character="DEFECT", ascension=ascension, seed="ZDMAPSTART")
            player = env.envs[0].player()["snapshot"]
            samples = [sample for act in range(3) for i in range(args.runs_per_ascension)
                       for sample in walk_act(env, ascension, f"ZDMAP{ascension}{act}{i:04d}", act, player)]
            report(f"A{ascension}", samples)
            combined.extend(samples)
        if args.winged_boots:
            saved = json.loads(player)
            saved["relics"].append({"id": "RELIC.WINGED_BOOTS", "floor_added_to_deck": 1})
            samples = list(walk_act(env, 10, "ZDBOOTS", 1, json.dumps(saved), boots=True))
            assert samples[-1][3] is False
            report("A10 Winged Boots", samples)
    report("Total", combined)


if __name__ == "__main__":
    main()

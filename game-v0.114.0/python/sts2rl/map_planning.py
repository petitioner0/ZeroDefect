"""Legal autoregressive prefixes of the public Current-to-Boss DAG."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sts2env import ActionKind, ContentId, DecisionKind, NodeId, Obs

from .map_gnn import MapTopology


# The remaining allowance is part of virtual reachability, never a change to the player.
ReachableNodes = tuple[tuple[NodeId, int], ...]


@dataclass(frozen=True)
class MapChoice:
    token: int  # first real node ID, then a node type ID
    node_type: ContentId
    reachable: ReachableNodes

    @property
    def node_ids(self) -> tuple[NodeId, ...]:
        return tuple(dict.fromkeys(node for node, _ in self.reachable))


@dataclass(frozen=True)
class MapDecision:
    graph: PlanningGraph
    prefix: tuple[ContentId, ...]
    choices: tuple[MapChoice, ...]
    first_choice: MapChoice | None = None
    position: ReachableNodes = ()
    ready_to_execute: bool = False


@dataclass(frozen=True)
class PlannedPath:
    next_node_id: NodeId
    node_type_ids: tuple[ContentId, ...]


class PlanningGraph:
    def __init__(self, observation: Obs, topology: MapTopology, max_length: int) -> None:
        if observation.decision != DecisionKind.MAP or observation.map_boss_node_id is None:
            raise ValueError("地图规划需要格式 32 的地图决策帧")
        self.topology = topology
        self.boss = NodeId(observation.map_boss_node_id)
        nodes = {node.node_id: node for node in topology.nodes}
        self._types = {node.node_id: node.node_type_id for node in topology.nodes}
        boss_type = self._types[self.boss]
        free_uses = observation.map_free_travel_uses
        layers = defaultdict(list)
        for node in topology.nodes:
            if node.node_type_id != boss_type:
                layers[node.layer].append(node.node_id)
        self._edges = {}
        minimum_cost = {self.boss: 0}
        for node in topology.nodes:
            ordinary = node.successor_ids
            if any(nodes[child].layer != node.layer + 1 for child in ordinary):
                raise ValueError("地图连线必须指向下一层")
            extra = () if not free_uses or node.node_type_id == boss_type else (
                child for child in layers[node.layer + 1] if child not in ordinary
            )
            edges = tuple((child, 0) for child in ordinary) + tuple((child, 1) for child in extra)
            reachable = [(child, cost) for child, cost in edges if child in minimum_cost]
            self._edges[node.node_id] = reachable
            if reachable:
                minimum_cost[node.node_id] = min(cost + minimum_cost[child] for child, cost in reachable)
        self._minimum_cost = minimum_cost

        map_obs = observation.map
        current = next((node.node_id for node in map_obs.nodes if node.current), None)
        by_source = {node.entity.instance_id: node.node_id for node in map_obs.nodes}
        legal = dict(self._edges[current]) if current is not None else {}
        first = []
        for kind, source, *_ in observation.cand_ints:
            if kind != ActionKind.MAP_MOVE:
                continue
            node = by_source[int(source)]
            if current is not None and node not in legal:
                continue
            remaining = free_uses - legal.get(node, 0)
            if minimum_cost.get(node, float("inf")) <= remaining:
                first.append(MapChoice(node, self._types[node], ((node, remaining),)))
        if not first:
            raise ValueError("当前地图没有可延伸到最终 Boss 的首跳")
        if any(nodes[self.boss].layer - nodes[choice.token].layer + 1 > max_length for choice in first):
            raise ValueError(f"完整路径超出地图策略上限 {max_length}")
        self._first = tuple(first)

    @property
    def initial(self) -> MapDecision:
        return MapDecision(self, (), self._first)

    def _successors(self, reachable: ReachableNodes) -> tuple[MapChoice, ...]:
        by_type = defaultdict(set)
        for node, remaining in reachable:
            for child, cost in self._edges[node]:
                budget = remaining - cost
                if budget >= self._minimum_cost[child]:
                    by_type[self._types[child]].add((child, budget))
        return tuple(MapChoice(kind, kind, tuple(sorted(destinations)))
                     for kind, destinations in sorted(by_type.items()))

    def advance(self, decision: MapDecision, action: int) -> MapDecision:
        choice = decision.choices[action]
        prefix = (*decision.prefix, choice.node_type)
        first = decision.first_choice or choice
        if choice.node_ids == (self.boss,):
            # A singleton marks the deterministic real move. Its value conditions on the full plan.
            return MapDecision(self, prefix, (first,), first, choice.reachable, ready_to_execute=True)
        return MapDecision(self, prefix, self._successors(choice.reachable), first, choice.reachable)

    def lookahead(self, choice: MapChoice, depth: int) -> tuple[tuple[ContentId, ...], ...]:
        """All distinct legal local type sequences within one next-position choice."""
        if depth == 1 or choice.node_ids == (self.boss,):
            return ((choice.node_type,),)
        return tuple((choice.node_type, *suffix)
                     for successor in self._successors(choice.reachable)
                     for suffix in self.lookahead(successor, depth - 1))

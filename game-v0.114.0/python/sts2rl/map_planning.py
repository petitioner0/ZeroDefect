"""Legal autoregressive prefixes of the public Current-to-Boss DAG."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sts2env import ContentId, NodeId, Obs

from .map_gnn import MapTopology
from .policy_observation import MapPolicyObservation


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


class PlanningRules:
    """Static transitions and local paths shared by roots on one Act map."""

    def __init__(self, topology: MapTopology, boss: NodeId, flying: bool) -> None:
        self.topology = topology
        self.boss = boss
        self.nodes = {node.node_id: node for node in topology.nodes}
        self._types = {node.node_id: node.node_type_id for node in topology.nodes}
        boss_type = self._types[self.boss]
        layers = defaultdict(list)
        for node in topology.nodes:
            if node.node_type_id != boss_type:
                layers[node.layer].append(node.node_id)
        self._edges = {}
        minimum_cost = {self.boss: 0}
        for node in topology.nodes:
            ordinary = node.successor_ids
            if any(self.nodes[child].layer != node.layer + 1 for child in ordinary):
                raise ValueError("地图连线必须指向下一层")
            extra = () if not flying or node.node_type_id == boss_type else (
                child for child in layers[node.layer + 1] if child not in ordinary
            )
            edges = tuple((child, 0) for child in ordinary) + tuple((child, 1) for child in extra)
            reachable = [(child, cost) for child, cost in edges if child in minimum_cost]
            self._edges[node.node_id] = reachable
            if reachable:
                minimum_cost[node.node_id] = min(cost + minimum_cost[child] for child, cost in reachable)
        self._minimum_cost = minimum_cost
        self._successor_cache: dict[ReachableNodes, tuple[MapChoice, ...]] = {}
        self._path_cache: dict[tuple[ContentId, ReachableNodes, int], tuple[tuple[ContentId, ...], ...]] = {}
        self._index_cache: dict[ReachableNodes, tuple[int, ...]] = {}

    def first_choices(self, current: NodeId | None, legal_nodes: tuple[NodeId, ...],
                      free_uses: int, max_length: int) -> tuple[MapChoice, ...]:
        legal = dict(self._edges[current]) if current is not None else {}
        first = []
        for node in legal_nodes:
            if current is not None and node not in legal:
                continue
            remaining = free_uses - legal.get(node, 0)
            if self._minimum_cost.get(node, float("inf")) <= remaining:
                first.append(MapChoice(node, self._types[node], ((node, remaining),)))
        if not first:
            raise ValueError("当前地图没有可延伸到最终 Boss 的首跳")
        if any(self.nodes[self.boss].layer - self.nodes[choice.token].layer + 1 > max_length for choice in first):
            raise ValueError(f"完整路径超出地图策略上限 {max_length}")
        return tuple(first)

    def successors(self, reachable: ReachableNodes) -> tuple[MapChoice, ...]:
        cached = self._successor_cache.get(reachable)
        if cached is not None:
            return cached
        by_type = defaultdict(set)
        for node, remaining in reachable:
            for child, cost in self._edges[node]:
                budget = remaining - cost
                if budget >= self._minimum_cost[child]:
                    by_type[self._types[child]].add((child, budget))
        choices = tuple(MapChoice(kind, kind, tuple(sorted(destinations)))
                        for kind, destinations in sorted(by_type.items()))
        self._successor_cache[reachable] = choices
        return choices

    def indices(self, reachable: ReachableNodes) -> tuple[int, ...]:
        cached = self._index_cache.get(reachable)
        if cached is None:
            cached = self.topology.rows_for(dict.fromkeys(node for node, _ in reachable))
            self._index_cache[reachable] = cached
        return cached

    def lookahead(self, choice: MapChoice, depth: int) -> tuple[tuple[ContentId, ...], ...]:
        key = (choice.node_type, choice.reachable, depth)
        cached = self._path_cache.get(key)
        if cached is not None:
            return cached
        if depth == 1 or choice.node_ids == (self.boss,):
            paths = ((choice.node_type,),)
        else:
            paths = tuple((choice.node_type, *suffix)
                          for successor in self.successors(choice.reachable)
                          for suffix in self.lookahead(successor, depth - 1))
        self._path_cache[key] = paths
        return paths


class PlanningGraph:
    def __init__(self, observation: Obs | MapPolicyObservation, topology: MapTopology, max_length: int, *,
                 rules: PlanningRules | None = None) -> None:
        frame = MapPolicyObservation.from_frame(observation) if isinstance(observation, Obs) else observation
        map_obs = frame.map
        if map_obs.boss_node_id is None:
            raise ValueError("地图规划需要格式 32 的最终 Boss 节点 ID")
        self.topology = topology
        self.boss = map_obs.boss_node_id
        self.rules = rules if rules is not None else PlanningRules(topology, self.boss, bool(map_obs.free_travel_uses))
        current = next((node.node_id for node in map_obs.nodes if node.current), None)
        self._first = self.rules.first_choices(current, frame.legal_nodes, map_obs.free_travel_uses, max_length)

    @property
    def initial(self) -> MapDecision:
        return MapDecision(self, (), self._first)

    def advance(self, decision: MapDecision, action: int) -> MapDecision:
        choice = decision.choices[action]
        prefix = (*decision.prefix, choice.node_type)
        first = decision.first_choice or choice
        if choice.node_ids == (self.boss,):
            # A singleton marks the deterministic real move. Its value conditions on the full plan.
            return MapDecision(self, prefix, (first,), first, choice.reachable, ready_to_execute=True)
        return MapDecision(self, prefix, self.rules.successors(choice.reachable), first, choice.reachable)

    def lookahead(self, choice: MapChoice, depth: int) -> tuple[tuple[ContentId, ...], ...]:
        """All distinct legal local type sequences within one next-position choice."""
        return self.rules.lookahead(choice, depth)

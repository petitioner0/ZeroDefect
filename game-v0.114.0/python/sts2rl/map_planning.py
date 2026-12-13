"""UCT over public map prefixes. No engine simulation or model dependencies."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import log, sqrt
from random import Random

from sts2env import ContentId, NodeId
from .map_gnn import MapTopology


@dataclass(frozen=True)
class PlannedPath:
    node_ids: tuple[NodeId, ...]
    node_type_ids: tuple[ContentId, ...]

    @property
    def next_node_id(self) -> NodeId:
        return self.node_ids[0]


# Each edge carries the remaining Winged Boots budget AFTER the hop.
Position = tuple[NodeId, int]


class PlanningRules:
    """Share legal suffixes, but never merge search statistics at a DAG join."""

    def __init__(self, topology: MapTopology, boss: NodeId, flying: bool) -> None:
        self.boss = boss
        self.nodes = {n.node_id: n for n in topology.nodes}
        boss_type = self.nodes[boss].node_type_id
        layers = defaultdict(list)
        for n in topology.nodes:
            if n.node_type_id != boss_type:
                layers[n.layer].append(n.node_id)

        self.edges = {}
        self.cost = {boss: 0}
        self._cache = {}
        for n in topology.nodes:  # reverse topological order
            ordinary = n.successor_ids
            if any(self.nodes[x].layer != n.layer + 1 for x in ordinary):
                raise ValueError("地图连线必须指向下一层")
            edges = {x: 0 for x in ordinary if x in self.cost}
            if flying and n.node_type_id != boss_type:
                edges.update({x: 1 for x in layers[n.layer + 1] if x not in ordinary and x in self.cost})
            self.edges[n.node_id] = edges
            if edges and n.node_id != boss:
                self.cost[n.node_id] = min(self.cost[x] + fee for x, fee in edges.items())

    def successors(self, pos: Position) -> tuple[Position, ...]:
        if pos not in self._cache:
            node, uses = pos
            self._cache[pos] = tuple((x, uses - fee) for x, fee in self.edges[node].items()
                                     if uses - fee >= self.cost[x])
        return self._cache[pos]

    def first(self, current: NodeId | None, legal: tuple[NodeId, ...], uses: int,
              max_length: int) -> tuple[Position, ...]:
        if current is None:
            choices = tuple((x, uses) for x in dict.fromkeys(legal) if self.cost.get(x, float("inf")) <= uses)
        else:
            choices = tuple(pos for pos in self.successors((current, uses)) if pos[0] in legal)
        if not choices:
            raise ValueError("当前地图没有可延伸到最终 Boss 的首跳")
        if any(self.nodes[self.boss].layer - self.nodes[x].layer + 1 > max_length for x, _ in choices):
            raise ValueError(f"完整路径超出地图上限 {max_length}")
        return choices


@dataclass(slots=True)
class _Prefix:
    options: list[Position]
    children: dict[NodeId, _Prefix] = field(default_factory=dict)
    visits: int = 0
    pending: int = 0
    total: float = 0.

    def uct(self, factor: float) -> float:
        # In-flight completions reserve visits with no reward until the batch returns.
        n = self.visits + self.pending
        return self.total / n + factor / sqrt(n)


@dataclass(slots=True)
class Pending:
    path: tuple[NodeId, ...]
    chain: list[_Prefix]

    def backup(self, value: float) -> None:
        for node in self.chain:
            node.pending -= 1
            node.visits += 1
            node.total += value


class PathSearch:
    """Lazy prefix tree. Reserving a leaf immediately removes it from the frontier."""

    def __init__(self, rules: PlanningRules, first: tuple[Position, ...], rng: Random, exploration: float):
        self.rules = rules
        self.root = _Prefix(list(first))
        self.rng = rng
        self.exploration = exploration

    def reserve(self) -> Pending | None:
        node = self.root
        if not node.options and not node.children:
            return None
        chain = [node]
        path = []
        # Select until expansion. The rest of a new branch is a random legal
        # completion, materialized too so future samples cannot repeat this leaf.
        while True:
            if node.options:
                pos = node.options.pop(self.rng.randrange(len(node.options)))
                dest = pos[0]
                child = _Prefix([] if dest == self.rules.boss else list(self.rules.successors(pos)))
                node.children[dest] = child
            else:
                factor = self.exploration * sqrt(log(1 + node.visits + node.pending))
                dest = max(node.children, key=lambda x: node.children[x].uct(factor))
                child = node.children[dest]
            path.append(dest)
            chain.append(child)
            node = child
            if dest == self.rules.boss:
                break

        for parent, dest in zip(reversed(chain[:-1]), reversed(path)):
            del parent.children[dest]
            if parent.children or parent.options:
                break
        for node in chain:
            node.pending += 1
        return Pending(tuple(path), chain)

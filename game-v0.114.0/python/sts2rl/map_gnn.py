"""Reverse DAG encoding of the permanent links on the public Act map."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import silu

from sts2env import ContentId, MapObservation, NodeId, Obs, TokenKind
from sts2env.observation import _node_id


@dataclass(frozen=True)
class TopologyNode:
    node_id: NodeId
    node_type_id: ContentId
    layer: int
    successor_ids: tuple[NodeId, ...]


@dataclass(frozen=True)
class _ReverseLayer:
    start: int
    end: int
    successor_width: int
    successor_rows: tuple[int, ...]


@dataclass(frozen=True)
class MapTopology:
    """Static graph in reverse layer order. Node IDs address rows and edges."""

    nodes: tuple[TopologyNode, ...]
    _layers: tuple[_ReverseLayer, ...] = field(init=False, repr=False, compare=False)
    _hash: int = field(init=False, repr=False, compare=False)

    @classmethod
    def from_map(cls, observation: MapObservation) -> MapTopology:
        return cls(tuple(TopologyNode(node.node_id, node.node_type_id, node.layer, node.successor_ids)
                         for node in observation.nodes))

    @classmethod
    def from_frame(cls, obs: Obs) -> MapTopology | None:
        rows = np.flatnonzero(obs.tok_ints[:, 0] == TokenKind.MAP_NODE)
        if not rows.size:
            return None
        fields = obs.tok_feats[rows]
        static = np.column_stack((obs.tok_ints[rows, 1], fields[:, :2], fields[:, 5:])).astype(np.int32)
        return _topology(static.shape[1], static.tobytes())

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("地图拓扑至少需要一个节点")
        ordered = sorted(self.nodes, key=lambda node: (-node.layer, node.node_id))
        nodes = tuple(TopologyNode(node.node_id, node.node_type_id, node.layer, tuple(sorted(node.successor_ids)))
                      for node in ordered)
        rows = {node.node_id: row for row, node in enumerate(nodes)}
        if len(rows) != len(nodes):
            raise ValueError("地图拓扑包含重复的节点 ID")

        reverse_layers = []
        start = 0
        for layer, group in groupby(nodes, key=lambda node: node.layer):
            level = tuple(group)
            width = max(len(node.successor_ids) for node in level)
            successor_rows = []
            for node in level:
                if len(set(node.successor_ids)) != len(node.successor_ids):
                    raise ValueError(f"地图节点 {node.node_id} 包含重复后继")
                for successor in node.successor_ids:
                    row = rows.get(successor)
                    if row is None or nodes[row].layer <= layer:
                        raise ValueError(f"地图节点 {node.node_id} 的后继 {successor} 必须位于更深层")
                    successor_rows.append(row + 1)  # 0 is the zero vector used for padding.
                successor_rows.extend([0] * (width - len(node.successor_ids)))
            end = start + len(level)
            reverse_layers.append(_ReverseLayer(start, end, width, tuple(successor_rows)))
            start = end

        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "_layers", tuple(reverse_layers))
        object.__setattr__(self, "_hash", hash(nodes))

    def __hash__(self) -> int:
        return self._hash


@lru_cache(maxsize=512)
def _topology(width: int, static: bytes) -> MapTopology:
    rows = np.frombuffer(static, dtype=np.int32).reshape(-1, width)
    return MapTopology(tuple(
        TopologyNode(_node_id((layer, column)), ContentId(content), layer,
                     tuple(_node_id((edges[i], edges[i + 1])) for i in range(0, 2 * count, 2)))
        for content, layer, column, count, *edges in rows.tolist()
    ))


@dataclass(frozen=True)
class MapTokens:
    frames: tuple[tuple[MapTopology | None, tuple[int, ...]], ...]
    graphs: tuple[MapTopology, ...]
    token_rows: Tensor
    node_rows: Tensor

    @classmethod
    def pack(cls, frames: Iterable[tuple[MapTopology | None, tuple[int, ...]]],
             width: int, device: torch.device | str | None) -> MapTokens:
        frames = tuple(frames)
        offsets = {}
        token_rows, node_rows = [], []
        size = 0
        for frame, (topology, rows) in enumerate(frames):
            if topology is None:
                continue
            if topology not in offsets:
                offsets[topology] = size
                size += len(topology.nodes)
            token_rows.extend(frame * width + row for row in rows)
            node_rows.extend(range(offsets[topology], offsets[topology] + len(rows)))
        indices = torch.tensor([token_rows, node_rows], dtype=torch.long, device=device)
        return cls(frames, tuple(offsets), *indices.unbind())


class ReverseDAGGNN(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        if vocab_size < 1 or hidden_size < 1:
            raise ValueError("地图 GNN 需要节点类型词表和正数 hidden_size")
        self.hidden_size = hidden_size
        self.node_type_embedding = nn.Embedding(vocab_size, hidden_size)
        self.geometry = nn.Linear(3, hidden_size, bias=False)
        self.update = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, graphs: Iterable[MapTopology]) -> dict[MapTopology, Tensor]:
        """Combine disconnected maps into one reverse sweep, returning canonical node rows."""
        graphs = tuple(dict.fromkeys(graphs))
        if not graphs:
            return {}
        groups = {}
        for graph in graphs:
            for level in graph._layers:
                groups.setdefault(graph.nodes[level.start].layer, []).append((graph, level))

        # Edges point into the already encoded prefix (0 is padding). Keep an
        # inverse permutation to restore each map's canonical node order.
        rows = {graph: [0] for graph in graphs}
        types, geometry, edges, layers = [], [], [], []
        for layer in sorted(groups, reverse=True):
            blocks = groups[layer]
            width = max(level.successor_width for _, level in blocks)
            start = len(types)
            for graph, level in blocks:
                offsets = rows[graph]
                for i in range(level.start, level.end):
                    node = graph.nodes[i]
                    types.append(node.node_type_id)
                    geometry.append((layer / 16, (node.node_id & 0xffff) / 8, len(node.successor_ids)))
                    j = (i - level.start) * level.successor_width
                    edges.extend(offsets[r] for r in level.successor_rows[j:j + level.successor_width])
                    edges.extend([0] * (width - level.successor_width))
                    offsets.append(len(types))
            layers.append((len(types) - start, width))

        device = self.node_type_embedding.weight.device
        order = [r for graph in graphs for r in rows[graph][1:]]
        indices = torch.tensor(types + edges + order, dtype=torch.long, device=device)
        own = self.node_type_embedding(indices[:len(types)])
        own = own + self.geometry(own.new_tensor(geometry))
        encoded = [own.new_zeros(1, self.hidden_size)]
        offset = len(types)
        for chunk, (_, width) in zip(own.split([n for n, _ in layers]), layers):
            if width:
                end = offset + len(chunk) * width
                successors = torch.cat(encoded).index_select(0, indices[offset:end])
                pooled = successors.view(len(chunk), width, -1).sum(1)
                offset = end
            else:
                pooled = torch.zeros_like(chunk)
            encoded.append(silu(self.update(torch.cat((chunk, pooled), dim=-1))))
        flat = torch.cat(encoded).index_select(0, indices[offset:])
        return dict(zip(graphs, flat.split([len(g.nodes) for g in graphs]), strict=True))


class RolloutTopologyCache:
    """Reuse whole-map embeddings within one rollout weight version."""

    def __init__(self, encoder: ReverseDAGGNN, *, max_maps: int = 128) -> None:
        if max_maps < 1:
            raise ValueError("地图缓存至少需要一个槽位")
        self.encoder = encoder
        self.max_maps = max_maps
        self._stamp: tuple | None = None
        self._maps: OrderedDict[MapTopology, Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @torch.no_grad()
    def get_many(self, graphs: Iterable[MapTopology]) -> dict[MapTopology, Tensor]:
        # In-place optimizer steps and weight loads advance the tensor version counters.
        params = tuple((id(p), None if p.is_inference() else p._version, p.device, p.dtype)
                       for p in self.encoder.parameters())
        device_type = self.encoder.node_type_embedding.weight.device.type
        autocast = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
        stamp = (params, autocast)
        if stamp != self._stamp:
            self._maps.clear()
            self._stamp = stamp

        result = {}
        missing = []
        for graph in dict.fromkeys(graphs):
            if graph in self._maps:
                self.hits += 1
                result[graph] = self._maps[graph]
                self._maps.move_to_end(graph)
            else:
                missing.append(graph)
        self.misses += len(missing)
        for graph, embedding in self.encoder(missing).items():
            # Cache single-map storage, not a view retaining an entire inference batch.
            result[graph] = self._maps[graph] = embedding.clone()
            if len(self._maps) > self.max_maps:
                self._maps.popitem(last=False)
        return result

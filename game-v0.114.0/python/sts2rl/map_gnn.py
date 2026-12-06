"""Reverse DAG encoding of the permanent links on the public Act map."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import groupby

import torch
from torch import Tensor, nn
from torch.nn.functional import silu

from sts2env import ContentId, EntityVocabulary, MapObservation, NodeId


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
    _rows: dict[NodeId, int] = field(init=False, repr=False, compare=False)
    _layers: tuple[_ReverseLayer, ...] = field(init=False, repr=False, compare=False)
    _hash: int = field(init=False, repr=False, compare=False)

    @classmethod
    def from_map(cls, observation: MapObservation) -> MapTopology:
        return cls(tuple(TopologyNode(node.node_id, node.node_type_id, node.layer, node.successor_ids)
                         for node in observation.nodes))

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
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_layers", tuple(reverse_layers))
        object.__setattr__(self, "_hash", hash(nodes))

    def __hash__(self) -> int:
        return self._hash

    def rows_for(self, node_ids: Iterable[NodeId]) -> tuple[int, ...]:
        return tuple(self._rows[node_id] for node_id in node_ids)


@dataclass(frozen=True)
class TopologyEmbeddings:
    topology: MapTopology
    values: Tensor  # [nodes, hidden_size], aligned with topology.nodes

    def __getitem__(self, node_id: NodeId) -> Tensor:
        return self.values[self.topology._rows[node_id]]

    def for_next_nodes(self, next_node_ids: Iterable[NodeId]) -> Tensor:
        """One row per candidate, addressed by its immediate destination."""
        rows = self.topology.rows_for(next_node_ids)
        return self.values.index_select(0, self.values.new_tensor(rows, dtype=torch.long))


class ReverseDAGGNN(nn.Module):
    def __init__(self, node_type_ids: Iterable[ContentId], hidden_size: int = 64, *,
                 content_embedding: nn.Embedding | None = None) -> None:
        super().__init__()
        types = sorted(set(node_type_ids))
        if not types or hidden_size < 1:
            raise ValueError("地图 GNN 需要节点类型词表和正数 hidden_size")
        self.hidden_size = hidden_size
        self._type_rows = ({node_type: row for row, node_type in enumerate(types)} if content_embedding is None
                           else {node_type: node_type for node_type in types})
        self.node_type_embedding = (nn.Embedding(len(types), hidden_size)
                                    if content_embedding is None else content_embedding)
        self.type_projection = (nn.Identity() if content_embedding is None else
                                nn.Linear(content_embedding.embedding_dim, hidden_size))
        self.update = nn.Linear(2 * hidden_size, hidden_size)

    @classmethod
    def from_vocabulary(cls, vocabulary: EntityVocabulary, hidden_size: int = 64, *,
                        content_embedding: nn.Embedding | None = None) -> ReverseDAGGNN:
        return cls([ContentId(i) for i, key in enumerate(vocabulary.keys) if key.startswith("MAPNODE:")], hidden_size,
                   content_embedding=content_embedding)

    def forward(self, topology: MapTopology) -> TopologyEmbeddings:
        """Recompute from the raw graph with autograd for training."""
        types = [self._type_rows[node.node_type_id] for node in topology.nodes]
        own_types = self.type_projection(
            self.node_type_embedding(self.node_type_embedding.weight.new_tensor(types, dtype=torch.long)))
        encoded_rows = [own_types.new_zeros(self.hidden_size)]
        encoded_layers = []
        for layer in topology._layers:
            own = own_types[layer.start:layer.end]
            if layer.successor_width:
                successors = torch.stack([encoded_rows[row] for row in layer.successor_rows])
                pooled = successors.reshape(len(own), layer.successor_width, self.hidden_size).sum(dim=1)
            else:
                pooled = torch.zeros_like(own)
            encoded = silu(self.update(torch.cat((own, pooled), dim=-1)))
            encoded_rows.extend(encoded.unbind(0))
            encoded_layers.append(encoded)
        return TopologyEmbeddings(topology, torch.cat(encoded_layers, dim=0))


class RolloutTopologyCache:
    """Reuse whole-map embeddings within one rollout weight version."""

    def __init__(self, encoder: ReverseDAGGNN, *, max_maps: int = 128) -> None:
        if max_maps < 1:
            raise ValueError("地图缓存至少需要一个槽位")
        self.encoder = encoder
        self.max_maps = max_maps
        self._stamp: tuple | None = None
        self._maps: OrderedDict[MapTopology, TopologyEmbeddings] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @torch.no_grad()
    def get(self, topology: MapTopology, *, parameter_version: int) -> TopologyEmbeddings:
        # In-place optimizer steps and weight loads advance the tensor version counters.
        params = tuple((id(p), None if p.is_inference() else p._version, p.device, p.dtype)
                       for p in self.encoder.parameters())
        device_type = self.encoder.node_type_embedding.weight.device.type
        autocast = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
        stamp = (parameter_version, params, autocast)
        if stamp != self._stamp:
            self._maps.clear()
            self._stamp = stamp

        cached = self._maps.get(topology)
        if cached is None:
            self.misses += 1
            cached = self.encoder(topology)
            self._maps[topology] = cached
            if len(self._maps) > self.max_maps:
                self._maps.popitem(last=False)
        else:
            self.hits += 1
            self._maps.move_to_end(topology)
        return cached

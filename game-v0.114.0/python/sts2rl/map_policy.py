"""Autoregressive Current-to-Boss policy and per-prefix critic."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor, nn

from sts2env import EntityVocabulary, Obs

from .map_cuda_graphs import MapScoreGraphs
from .map_gnn import MapTopology, ReverseDAGGNN, RolloutTopologyCache, TopologyEmbeddings
from .map_planning import MapDecision, PlannedPath, PlanningGraph, PlanningRules
from .policy_observation import MapPolicyObservation
from .policy_tokens import EntityEncoderConfig, StateTokens, StrategicPath, TokenEncoder, pack_states


MAP_FIELDS = dict(
    state=8, act=0, boss=0, card=1, growth=1, enchantment=2, affliction=1, customization=2, rider=0,
    relic=3, counter=1, relic_hp=2, potion=0, node=4, quest=0,
)
EXTENDED_MAP_FIELDS = MAP_FIELDS | {"state": MAP_FIELDS["state"] + 4}


@dataclass(frozen=True)
class MapPolicyConfig:
    state_hidden_size: int = 128
    state_layers: int = 2
    state_attention_heads: int = 4
    state_ffn_dimension: int = 512
    state_pre_layer_norm: bool = True
    state_dropout: float = 0.0
    path_hidden_size: int = 128
    path_layers: int = 4
    path_attention_heads: int = 4
    path_ffn_dimension: int = 512
    path_pre_layer_norm: bool = True
    path_dropout: float = 0.0
    path_max_length: int = 32
    path_batch_size: int = 512
    lookahead_depth: int = 4
    gnn_hidden_size: int = 64
    policy_hidden_size: int = 128
    critic_hidden_size: int = 128
    use_gnn: bool = True
    topology_cache_size: int = 128
    extended_observation: bool = False


@dataclass(frozen=True)
class MapTopologyBatch:
    graphs: tuple[MapTopology, ...]
    members: Tensor
    segments: Tensor
    counts: Tensor


@dataclass(frozen=True)
class MapStepBatch:
    decisions: tuple[MapDecision, ...]
    prefixes: StrategicPath
    paths: StrategicPath
    action_mask: Tensor
    decision_rows: Tensor  # decision owning each flattened next-position candidate
    candidate_slots: Tensor
    path_rows: Tensor  # candidate owning each flattened local path
    path_counts: Tensor
    state_rows: Tensor
    topology: MapTopologyBatch | None
    prefix_update: Tensor | None = None


@dataclass(frozen=True)
class MapPolicyBatch:
    state: StateTokens
    state_rows: Tensor
    steps: MapStepBatch


@dataclass(frozen=True)
class MapSelection:
    decision: MapDecision
    action_index: int
    log_prob: float
    value: float


@dataclass(frozen=True)
class MapPlan:
    path: PlannedPath
    selections: tuple[MapSelection, ...]
    execution: MapSelection


def _padded_paths(paths: Sequence[tuple[int, ...]]) -> np.ndarray:
    width = max(map(len, paths), default=0)
    ids = np.full((len(paths), width), -1, dtype=np.int64)
    for row, path in enumerate(paths):
        ids[row, :len(path)] = path
    return ids


def _topology_segments(decisions: Sequence[MapDecision], graphs: tuple[MapTopology, ...]) -> tuple:
    offsets = {}
    offset = 0
    for graph in graphs:
        offsets[graph] = offset
        offset += len(graph.nodes)
    candidates, origins, positions = [], [], []
    for decision in decisions:
        graph = decision.graph.topology
        base = offsets[graph]
        indices = decision.graph.rules.indices
        candidates.extend(tuple(base + index for index in indices(choice.reachable)) for choice in decision.choices)
        origins.append(() if decision.first_choice is None else (base + graph.rows_for((decision.first_choice.token,))[0],))
        positions.append(tuple(base + index for index in indices(decision.position)))
    groups = candidates + origins + positions
    return ([index for group in groups for index in group],
            [segment for segment, group in enumerate(groups) for _ in group], [len(group) for group in groups])


def collate_map_observations(observations: Sequence[MapPolicyObservation], *,
                             device: torch.device | str | None = None,
                             extended_observation: bool = False) -> StateTokens:
    rows = [(obs.state, *obs.inventory, *obs.nodes) for obs in observations]
    return pack_states(rows, EXTENDED_MAP_FIELDS if extended_observation else MAP_FIELDS, device)[0]


def _collate_map_steps(decisions: Sequence[MapDecision], depth: int,
                       device: torch.device | str | None, state_rows: Sequence[int], *, use_gnn: bool,
                       graphs: tuple[MapTopology, ...] = (), prefix_update: Sequence[int] | None = None) -> MapStepBatch:
    sizes = [len(decision.choices) for decision in decisions]
    mask = np.arange(max(sizes))[None, :] < np.asarray(sizes)[:, None]
    rows = [row for row, size in enumerate(sizes) for _ in range(size)]
    slots = [slot for size in sizes for slot in range(size)]
    paths, owners, counts = [], [], []
    for decision in decisions:
        for choice in decision.choices:
            local = () if decision.ready_to_execute else decision.graph.lookahead(choice, depth)
            owners.extend([len(counts)] * len(local))
            counts.append(len(local))
            paths.extend(local)
    prefixes = _padded_paths([d.prefix for d in decisions]) if prefix_update is None else np.empty((0, 0), dtype=np.int64)
    host_fields = [prefixes, _padded_paths(paths), mask,
                   rows, slots, owners, counts, state_rows]
    if use_gnn:
        graphs = graphs or tuple(dict.fromkeys(d.graph.topology for d in decisions))
        host_fields.extend(_topology_segments(decisions, graphs))
    if prefix_update is not None:
        host_fields.append(prefix_update)
    arrays = [np.asarray(field, dtype=np.int64) for field in host_fields]
    packed = torch.from_numpy(np.concatenate([field.reshape(-1) for field in arrays])).to(device=device)
    fields = iter(part.reshape(field.shape) for part, field in zip(packed.split([x.size for x in arrays]), arrays))
    prefix_ids, path_ids, action_mask, rows, slots, owners, counts, state_ids = (next(fields) for _ in range(8))
    topology = MapTopologyBatch(graphs, next(fields), next(fields), next(fields)) if use_gnn else None
    return MapStepBatch(tuple(decisions), StrategicPath(prefix_ids, prefix_ids >= 0),
                        StrategicPath(path_ids, path_ids >= 0), action_mask.bool(),
                        rows, slots, owners, counts, state_ids, topology, next(fields) if prefix_update is not None else None)


def collate_map_steps(observations: Sequence[Obs], decisions: Sequence[MapDecision], lookahead_depth: int, *,
                      device: torch.device | str | None = None, use_gnn: bool = True,
                      extended_observation: bool = False) -> MapPolicyBatch:
    if len(observations) != len(decisions):
        raise ValueError("地图观测和规划决策的数量必须一致")
    unique = {}
    rows = [unique.setdefault(id(obs), (len(unique), obs))[0] for obs in observations]
    steps = _collate_map_steps(decisions, lookahead_depth, device, rows, use_gnn=use_gnn)
    frames = [MapPolicyObservation.from_frame(obs, extended_observation=extended_observation)
              for _, obs in unique.values()]
    state = collate_map_observations(frames, device=device, extended_observation=extended_observation)
    return MapPolicyBatch(state, steps.state_rows, steps)


class MapEncoder(TokenEncoder):
    def __init__(self, cfg: EntityEncoderConfig, *, extended_observation: bool) -> None:
        super().__init__(cfg, EXTENDED_MAP_FIELDS if extended_observation else MAP_FIELDS)
        self.raw_state[-1] = True  # is_preplan
        if extended_observation:
            self.raw_state[MAP_FIELDS["state"] - 1] = True  # hp_ratio

    def expand_preplan_column(self, values: Tensor) -> Tensor:
        rows, cols = self.projections["state"].weight.shape
        if values.shape == (rows, cols - 1):
            return torch.nn.functional.pad(values, (0, 1))
        return values

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "projections.state.weight"
        if key in state_dict:
            state_dict[key] = self.expand_preplan_column(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args)


class PathTransformer(nn.Module):
    def __init__(self, content_embedding: nn.Embedding, config: MapPolicyConfig) -> None:
        super().__init__()
        cfg = config
        width = cfg.path_hidden_size
        self.summary = nn.Parameter(torch.zeros(width))
        self.node_type_embedding = content_embedding
        self.type_projection = (nn.Identity() if content_embedding.embedding_dim == width else
                                nn.Linear(content_embedding.embedding_dim, width, bias=False))
        self.path_context_embedding = nn.Embedding(2, width)
        self.relative_position_embedding = nn.Embedding(cfg.path_max_length, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, cfg.path_attention_heads, cfg.path_ffn_dimension, cfg.path_dropout,
                activation="gelu", batch_first=True, norm_first=cfg.path_pre_layer_norm,
            )
            for _ in range(cfg.path_layers)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, path: StrategicPath, context: Tensor | None = None) -> Tensor:
        ids, mask = path.node_type_ids, path.valid_mask
        length = ids.shape[-1]
        limit = self.relative_position_embedding.num_embeddings
        if length > limit:
            raise ValueError(f"路径长度 {length} 超出地图策略上限 {limit}")
        positions = torch.arange(length, device=ids.device)
        tokens = (self.type_projection(self.node_type_embedding(ids.masked_fill(~mask, 0)))
                  + self.path_context_embedding.weight[int(context is not None)]
                  + self.relative_position_embedding(positions))
        summary = self.summary.expand(len(ids), -1) if context is None else context
        encoded = torch.cat((summary[:, None], tokens), dim=1)
        padding = torch.cat((mask.new_zeros((len(ids), 1)), ~mask), dim=1)
        for layer in self.layers:
            encoded = layer(encoded, src_key_padding_mask=padding)
        return self.norm(encoded[:, 0])


class MapPolicyModel(nn.Module):
    def __init__(self, vocabulary: EntityVocabulary, config: MapPolicyConfig | None = None) -> None:
        super().__init__()
        self.config = config or MapPolicyConfig()
        cfg = self.config
        if type(cfg.lookahead_depth) is not int or cfg.lookahead_depth < 1:
            raise ValueError("lookahead_depth 必须为正整数")
        if min(cfg.path_max_length, cfg.path_batch_size, cfg.path_layers, cfg.state_layers) < 1:
            raise ValueError("地图模型的路径上限、分块大小和 Transformer 层数必须为正数")
        self.state_encoder = MapEncoder(EntityEncoderConfig(
            len(vocabulary), cfg.state_hidden_size, cfg.state_layers, cfg.state_attention_heads,
            cfg.state_ffn_dimension, cfg.state_pre_layer_norm, cfg.state_dropout,
        ), extended_observation=cfg.extended_observation)
        self.path_transformer = PathTransformer(self.state_encoder.content_embedding, cfg)
        self.gnn = (ReverseDAGGNN.from_vocabulary(vocabulary, hidden_size=cfg.gnn_hidden_size,
                                              content_embedding=self.state_encoder.content_embedding)
                    if cfg.use_gnn else None)
        self._rollout_cache = RolloutTopologyCache(self.gnn, max_maps=cfg.topology_cache_size) if self.gnn is not None else None
        self._planning_rules: OrderedDict[tuple, PlanningRules] = OrderedDict()
        self._score_graphs: MapScoreGraphs | None = None
        topology_width = cfg.gnn_hidden_size if cfg.use_gnn else 0
        width = cfg.path_hidden_size
        self.path_context = nn.Linear(cfg.state_hidden_size + width + 3 * topology_width, width)
        self.candidate_head = nn.Sequential(nn.Linear(4 * width, cfg.policy_hidden_size),
                                            nn.GELU(), nn.Linear(cfg.policy_hidden_size, 1))
        self.critic_head = nn.Sequential(nn.Linear(cfg.state_hidden_size + 3 * width, cfg.critic_hidden_size),
                                         nn.GELU(), nn.Linear(cfg.critic_hidden_size, 1))

    def _encode_topologies(self, graphs: Sequence[MapTopology],
                           parameter_version: int | None) -> dict[MapTopology, TopologyEmbeddings]:
        if parameter_version is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("rollout 拓扑缓存仅可在 eval 和禁用梯度时使用")
        if self.gnn is None:
            return {}
        return {graph: (self.gnn(graph) if parameter_version is None else
                        self._rollout_cache.get(graph, parameter_version=parameter_version))
                for graph in dict.fromkeys(graphs)}

    def _encode_paths(self, path: StrategicPath, context: Tensor | None, *, use_graphs: bool) -> Tensor:
        if not use_graphs or self._score_graphs is None:
            return self.path_transformer(path, context)
        ids, mask = path.node_type_ids, path.valid_mask
        count, width = ids.shape
        bucket_count = min(1 << (count - 1).bit_length(), max(count, self.config.path_batch_size))
        bucket_width = min(1 << (width - 1).bit_length(), self.config.path_max_length) if width else 0
        pad = (0, bucket_width - width, 0, bucket_count - count)
        if not width and bucket_count != count:
            ids, mask = ids.new_empty((bucket_count, 0)), mask.new_empty((bucket_count, 0))
        elif any(pad):
            ids = torch.nn.functional.pad(ids, pad, value=-1)
            mask = torch.nn.functional.pad(mask, pad)
        inputs = (ids, mask)
        if context is not None:
            if bucket_count != count:
                context = torch.nn.functional.pad(context, (0, 0, 0, bucket_count - count))
            inputs += (context,)

        def encode(fixed: tuple[Tensor, ...]) -> Tensor:
            return self.path_transformer(StrategicPath(*fixed[:2]), fixed[2] if len(fixed) == 3 else None)

        return self._score_graphs.run(encode, inputs)[:count]

    def _score(self, state: Tensor, batch: MapStepBatch, embeddings: Tensor | None, *,
               use_graphs: bool = False) -> tuple[Tensor, Tensor]:
        prefixes = self._encode_paths(batch.prefixes, None, use_graphs=use_graphs)
        rows = batch.decision_rows
        features = [state.index_select(0, rows), prefixes.index_select(0, rows)]
        if embeddings is not None:
            indices = batch.topology
            if indices is None:
                raise ValueError("地图 GNN 缺少批量拓扑索引")
            selected = embeddings.index_select(0, indices.members)
            sum_dtype = torch.float32 if selected.dtype in (torch.bfloat16, torch.float16) else selected.dtype
            pooled = selected.new_zeros((len(indices.counts), selected.shape[-1]), dtype=sum_dtype)
            pooled.index_add_(0, indices.segments, selected.to(sum_dtype))
            pooled = (pooled / indices.counts.clamp_min(1)[:, None]).to(embeddings.dtype)
            candidates, origins, positions = pooled.split((len(rows), len(state), len(state)))
            features.extend((candidates, origins.index_select(0, rows), positions.index_select(0, rows)))
        query = self.path_context(torch.cat(features, dim=-1))

        # Normalize each candidate's path context independently of its number of local paths.
        local = query.new_zeros(query.shape, dtype=torch.float32)
        ids, mask = batch.paths.node_type_ids, batch.paths.valid_mask
        for start in range(0, len(ids), self.config.path_batch_size):
            chunk = slice(start, start + self.config.path_batch_size)
            owners = batch.path_rows[chunk]
            paths = self._encode_paths(StrategicPath(ids[chunk], mask[chunk]), query.index_select(0, owners),
                                       use_graphs=use_graphs)
            local.index_add_(0, owners, paths.float())
        local = local / batch.path_counts.clamp_min(1)[:, None]
        candidate = torch.cat((query, local.to(query.dtype)), dim=-1)
        pooled = candidate.new_zeros((len(state), candidate.shape[-1]), dtype=torch.float32)
        pooled.index_add_(0, rows, candidate.float())
        pooled = (pooled / batch.action_mask.sum(dim=1, keepdim=True)).to(candidate.dtype)
        scores = self.candidate_head(torch.cat((candidate, pooled.index_select(0, rows)), dim=-1)).squeeze(-1).float()
        logits = scores.new_full(batch.action_mask.shape, -torch.inf).index_put((rows, batch.candidate_slots), scores)
        value = self.critic_head(torch.cat((state, prefixes, pooled), dim=-1)).squeeze(-1)
        return logits, value

    def score(self, batch: MapPolicyBatch, *, parameter_version: int | None = None) -> tuple[Tensor, Tensor]:
        _, state = self.state_encoder(batch.state)
        topology = batch.steps.topology
        if self.gnn is not None and topology is None:
            raise ValueError("地图 GNN 缺少批量拓扑索引")
        graphs = topology.graphs if topology is not None else ()
        topologies = self._encode_topologies(graphs, parameter_version)
        embeddings = torch.cat([topologies[graph].values for graph in graphs]) if topologies else None
        return self._score(state.index_select(0, batch.state_rows), batch.steps, embeddings)

    def forward(self, batch: MapPolicyBatch) -> tuple[Tensor, Tensor]:
        return self.score(batch)

    def enable_cuda_graphs(self) -> None:
        device = next(self.parameters()).device
        if self.training or device.type != "cuda":
            raise ValueError("Map CUDA Graph 需要 CUDA 上的评估模型")
        self._score_graphs = MapScoreGraphs(device)

    def _planning_graph(self, frame: MapPolicyObservation, topology: MapTopology) -> PlanningGraph:
        boss = frame.map.boss_node_id
        if boss is None:
            raise ValueError("地图规划需要格式 32 的地图决策帧")
        flying = bool(frame.map.free_travel_uses)
        key = (topology, boss, flying)
        rules = self._planning_rules.get(key)
        if rules is None:
            rules = PlanningRules(topology, boss, flying)
            self._planning_rules[key] = rules
            if len(self._planning_rules) > self.config.topology_cache_size:
                self._planning_rules.popitem(last=False)
        else:
            self._planning_rules.move_to_end(key)
        return PlanningGraph(frame, topology, self.config.path_max_length, rules=rules)

    @torch.no_grad()
    def plan(self, observations: Sequence[Obs | MapPolicyObservation], *, topologies: Sequence[MapTopology] | None = None,
             parameter_version: int | None = None, generators: Sequence[torch.Generator] | None = None) -> tuple[MapPlan, ...]:
        """Reuse the unchanged entity state and topology across all choices of a complete plan."""
        device = next(self.parameters()).device
        cfg = self.config
        frames = [MapPolicyObservation.from_frame(obs, extended_observation=cfg.extended_observation)
                  if isinstance(obs, Obs) else obs for obs in observations]
        graphs = tuple(topologies) if topologies is not None else tuple(MapTopology.from_map(obs.map) for obs in frames)
        states = [self._planning_graph(obs, graph).initial for obs, graph in zip(frames, graphs, strict=True)]
        _, state = self.state_encoder(collate_map_observations(frames, device=device,
                                                              extended_observation=cfg.extended_observation))
        encoded = self._encode_topologies(graphs, parameter_version)
        graph_order = tuple(encoded)
        embeddings = torch.cat([encoded[graph].values for graph in graph_order]) if encoded else None
        device_prefixes = (torch.full((len(states), cfg.path_max_length), -1, dtype=torch.long, device=device)
                           if device.type == "cuda" else None)
        picked_types = None
        histories: list[list[MapSelection]] = [[] for _ in states]
        outputs: dict[int, MapPlan] = {}
        active = list(range(len(states)))
        while active:
            decisions = [states[row] for row in active]
            batch = _collate_map_steps(decisions, cfg.lookahead_depth, device, active, use_gnn=self.gnn is not None,
                                       graphs=graph_order, prefix_update=picked_types)
            if device_prefixes is not None:
                length = len(decisions[0].prefix)
                if batch.prefix_update is not None:
                    device_prefixes[batch.state_rows, length - 1] = batch.prefix_update
                prefix = device_prefixes[:, :length].index_select(0, batch.state_rows)
                batch = replace(batch, prefixes=StrategicPath(prefix, prefix >= 0))
            logits, values = self._score(state.index_select(0, batch.state_rows), batch, embeddings,
                                         use_graphs=not self.training)
            output = torch.cat((logits.log_softmax(dim=-1), values.float()[:, None]), dim=1).cpu()
            log_probs, values = output[:, :-1], output[:, -1].tolist()
            continuing = []
            picked_types = [] if device_prefixes is not None else None
            for row, decision, logp, value in zip(active, decisions, log_probs, values):
                if decision.ready_to_execute:
                    history = tuple(histories[row])
                    path = PlannedPath(decision.first_choice.node_ids[0], decision.prefix)
                    outputs[row] = MapPlan(path, history, MapSelection(decision, 0, 0.0, value))
                    continue
                generator = generators[row] if generators is not None else None
                action = (torch.multinomial(logp.exp(), 1, generator=generator).item()
                          if len(decision.choices) > 1 else 0)
                histories[row].append(MapSelection(decision, action, logp[action].item(), value))
                states[row] = decision.graph.advance(decision, action)
                continuing.append(row)
                if picked_types is not None:
                    picked_types.append(decision.choices[action].node_type)
            active = continuing
        return tuple(outputs[row] for row in range(len(states)))

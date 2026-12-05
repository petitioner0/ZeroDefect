"""Autoregressive Current-to-Boss policy and per-prefix critic."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from sts2env import EntityVocabulary, Obs

from .map_gnn import MapTopology, ReverseDAGGNN, RolloutTopologyCache, TopologyEmbeddings
from .map_planning import MapDecision, PlannedPath, PlanningGraph
from .policy_observation import MapPolicyObservation
from .policy_tokens import EntityEncoderConfig, StateTokens, StrategicPath, TokenEncoder, pack_states


MAP_FIELDS = dict(
    state=7, act=0, boss=0, card=1, growth=1, enchantment=2, affliction=1, customization=2, rider=0,
    relic=3, counter=1, relic_hp=2, potion=0, node=4, quest=0,
)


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


def _path_tensor(paths: Sequence[tuple[int, ...]], device: torch.device | str | None) -> StrategicPath:
    width = max(map(len, paths), default=0)
    ids = torch.tensor([(*path, *(0,) * (width - len(path))) for path in paths], device=device, dtype=torch.long)
    ids = ids.reshape(len(paths), width)
    lengths = torch.tensor([len(path) for path in paths], device=device, dtype=torch.long)
    return StrategicPath(ids, torch.arange(width, device=device)[None, :] < lengths[:, None])


def collate_map_observations(observations: Sequence[MapPolicyObservation], *,
                             device: torch.device | str | None = None) -> StateTokens:
    rows = [(obs.state, *obs.inventory, *obs.nodes) for obs in observations]
    return pack_states(rows, MAP_FIELDS, device)[0]


def _collate_map_steps(decisions: Sequence[MapDecision], depth: int,
                       device: torch.device | str | None) -> MapStepBatch:
    sizes = [len(decision.choices) for decision in decisions]
    mask = torch.arange(max(sizes), device=device)[None, :] < torch.tensor(sizes, device=device)[:, None]
    # Flatten on the host, avoiding a device synchronization for nonzero.
    rows = [row for row, size in enumerate(sizes) for _ in range(size)]
    slots = [slot for size in sizes for slot in range(size)]
    paths, owners, counts = [], [], []
    for row, slot in zip(rows, slots):
        decision = decisions[row]
        local = () if decision.ready_to_execute else decision.graph.lookahead(decision.choices[slot], depth)
        owners.extend([len(counts)] * len(local))
        counts.append(len(local))
        paths.extend(local)
    return MapStepBatch(tuple(decisions), _path_tensor([d.prefix for d in decisions], device),
                        _path_tensor(paths, device), mask,
                        torch.tensor(rows, device=device), torch.tensor(slots, device=device),
                        torch.tensor(owners, device=device, dtype=torch.long), torch.tensor(counts, device=device))


def collate_map_steps(observations: Sequence[Obs], decisions: Sequence[MapDecision], lookahead_depth: int, *,
                      device: torch.device | str | None = None) -> MapPolicyBatch:
    if len(observations) != len(decisions):
        raise ValueError("地图观测和规划决策的数量必须一致")
    unique = {}
    rows = [unique.setdefault(id(obs), (len(unique), obs))[0] for obs in observations]
    return MapPolicyBatch(collate_map_observations(
        [MapPolicyObservation.from_frame(obs) for _, obs in unique.values()], device=device),
                          torch.tensor(rows, device=device), _collate_map_steps(decisions, lookahead_depth, device))


class MapEncoder(TokenEncoder):
    def __init__(self, cfg: EntityEncoderConfig) -> None:
        super().__init__(cfg, MAP_FIELDS)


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
        ))
        self.path_transformer = PathTransformer(self.state_encoder.content_embedding, cfg)
        self.gnn = (ReverseDAGGNN.from_vocabulary(vocabulary, hidden_size=cfg.gnn_hidden_size,
                                              content_embedding=self.state_encoder.content_embedding)
                    if cfg.use_gnn else None)
        self._rollout_cache = RolloutTopologyCache(self.gnn, max_maps=cfg.topology_cache_size) if self.gnn is not None else None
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

    def _score(self, state: Tensor, batch: MapStepBatch,
               topologies: dict[MapTopology, TopologyEmbeddings]) -> tuple[Tensor, Tensor]:
        prefixes = self.path_transformer(batch.prefixes)
        rows = batch.decision_rows
        features = [state.index_select(0, rows), prefixes.index_select(0, rows)]
        if topologies:
            candidates, origins, positions = [], [], []
            for decision in batch.decisions:
                encoded = topologies[decision.graph.topology]
                candidates.extend(encoded.for_next_nodes(choice.node_ids).mean(dim=0) for choice in decision.choices)
                zero = encoded.values.new_zeros(encoded.values.shape[-1])
                origins.append(zero if decision.first_choice is None else encoded[decision.first_choice.token])
                nodes = tuple(dict.fromkeys(node for node, _ in decision.position))
                positions.append(encoded.for_next_nodes(nodes).mean(dim=0) if nodes else zero)
            features.extend((torch.stack(candidates), torch.stack(origins)[rows], torch.stack(positions)[rows]))
        query = self.path_context(torch.cat(features, dim=-1))

        # Normalize each candidate's path context independently of its number of local paths.
        local = query.new_zeros(query.shape, dtype=torch.float32)
        ids, mask = batch.paths.node_type_ids, batch.paths.valid_mask
        for start in range(0, len(ids), self.config.path_batch_size):
            chunk = slice(start, start + self.config.path_batch_size)
            owners = batch.path_rows[chunk]
            paths = self.path_transformer(StrategicPath(ids[chunk], mask[chunk]), query.index_select(0, owners))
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
        topologies = self._encode_topologies([d.graph.topology for d in batch.steps.decisions], parameter_version)
        return self._score(state.index_select(0, batch.state_rows), batch.steps, topologies)

    def forward(self, batch: MapPolicyBatch) -> tuple[Tensor, Tensor]:
        return self.score(batch)

    @torch.no_grad()
    def plan(self, observations: Sequence[Obs | MapPolicyObservation], *, topologies: Sequence[MapTopology] | None = None,
             parameter_version: int | None = None, generators: Sequence[torch.Generator] | None = None) -> tuple[MapPlan, ...]:
        """Reuse the unchanged entity state and topology across all choices of a complete plan."""
        device = next(self.parameters()).device
        cfg = self.config
        frames = [MapPolicyObservation.from_frame(obs) if isinstance(obs, Obs) else obs for obs in observations]
        graphs = tuple(topologies) if topologies is not None else tuple(MapTopology.from_map(obs.map) for obs in frames)
        states = [PlanningGraph(obs, graph, cfg.path_max_length).initial for obs, graph in zip(frames, graphs, strict=True)]
        _, state = self.state_encoder(collate_map_observations(frames, device=device))
        encoded = self._encode_topologies(graphs, parameter_version)
        histories: list[list[MapSelection]] = [[] for _ in states]
        outputs: dict[int, MapPlan] = {}
        active = list(range(len(states)))
        while active:
            decisions = [states[row] for row in active]
            batch = _collate_map_steps(decisions, cfg.lookahead_depth, device)
            indices = torch.tensor(active, device=device)
            logits, values = self._score(state.index_select(0, indices), batch, encoded)
            log_probs = logits.log_softmax(dim=-1).cpu()
            continuing = []
            for row, decision, logp, value in zip(active, decisions, log_probs, values.float().tolist()):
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
            active = continuing
        return tuple(outputs[row] for row in range(len(states)))

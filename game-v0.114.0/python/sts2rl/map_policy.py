"""Map g2: one contextual map per decision, batched values for complete paths."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from random import Random

import numpy as np
import torch
from torch import Tensor, nn

from sts2env import EntityVocabulary, NodeId, Obs
from .map_cuda_graphs import MapScoreGraphs
from .map_gnn import MapTopology, ReverseDAGGNN, RolloutTopologyCache
from .map_planning import PathSearch, PlannedPath, PlanningRules
from .policy_observation import Entity, project_map_tokens
from .policy_tokens import EntityEncoderConfig, TokenEncoder, pack_states


HEADS = ("act1_clear", "act2_clear", "victory")
MAP_FIELDS = dict(
    state=13, act=0, boss=0, card=1, growth=1, enchantment=2, affliction=1, customization=2, rider=0,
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
    path_layers: int = 2
    path_attention_heads: int = 4
    path_ffn_dimension: int = 512
    path_pre_layer_norm: bool = True
    path_dropout: float = 0.0
    path_max_length: int = 32
    path_batch_size: int = 512
    gnn_hidden_size: int = 64
    topology_cache_size: int = 128
    search_budget: int = 64
    search_batch_size: int = 16
    exploration: float = 1.0
    objective: str = "remaining_mean"

    def __post_init__(self):
        for key in ("path_max_length", "path_batch_size", "search_budget", "search_batch_size",
                    "state_layers", "path_layers", "topology_cache_size"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not isfinite(self.exploration) or self.exploration < 0 or self.objective not in ("remaining_mean", "victory"):
            raise ValueError("Invalid UCT exploration or Map objective")


@dataclass(frozen=True, slots=True)
class MapState:
    tokens: tuple[Entity, ...]
    topology: MapTopology
    node_offsets: tuple[int, ...]  # topology row -> state token, including interspersed quest attachments
    act: int
    floor: int
    current: NodeId | None
    legal: tuple[NodeId, ...]
    boss: NodeId
    boots: int
    ancient: bool

    @classmethod
    def from_frame(cls, obs: Obs, topology: MapTopology | None = None) -> MapState:
        if obs.map_boss_node_id is None:
            raise ValueError("地图规划需要最终 Boss 节点 ID")
        graph = topology or MapTopology.from_map(obs.map)
        state, inventory, nodes, legal, current, offsets = project_map_tokens(obs)
        boots = obs.map_free_travel_uses if obs.map_paths is None else obs.map_paths.free_travel_uses
        return cls((state, *inventory, *nodes), graph, tuple(offsets[n.node_id] for n in graph.nodes),
                   obs.act, obs.floor, current, legal, NodeId(obs.map_boss_node_id), boots, obs.ancient_relic_offer)


@dataclass(frozen=True, slots=True)
class MapPlan:
    state: MapState
    path: PlannedPath
    probabilities: tuple[float, ...]
    evaluated: int
    head: int | None  # First head included in the mean, or None for random routes.
    version: int

    @property
    def executed_node(self) -> NodeId | None:
        return None if self.state.ancient else self.path.next_node_id


def random_map_plan(obs: Obs, topology: MapTopology, generator: torch.Generator,
                    max_length: int, version: int) -> MapPlan:
    """Cold start: choose uniformly at each legal fork, without scoring any paths."""
    state = MapState.from_frame(obs, topology)
    rules = PlanningRules(topology, state.boss, bool(state.boots))
    choices = rules.first(state.current, state.legal, state.boots, max_length)
    rng = Random(torch.randint(2**32, (), generator=generator, dtype=torch.long).item())
    ids = []
    while True:
        pos = rng.choice(choices)
        ids.append(pos[0])
        if pos[0] == state.boss:
            break
        choices = rules.successors(pos)
    path = PlannedPath(tuple(ids), tuple(rules.nodes[n].node_type_id for n in ids))
    return MapPlan(state, path, (), 0, None, version)


class PathTransformer(nn.Module):
    def __init__(self, cfg: MapPolicyConfig):
        super().__init__()
        h = cfg.path_hidden_size
        self.project = nn.Linear(cfg.state_hidden_size, h)
        self.position = nn.Embedding(cfg.path_max_length + 1, h)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(h, cfg.path_attention_heads, cfg.path_ffn_dimension, cfg.path_dropout,
                                       activation="gelu", batch_first=True, norm_first=cfg.path_pre_layer_norm)
            for _ in range(cfg.path_layers))
        self.norm = nn.LayerNorm(h)
        self.heads = nn.ModuleDict({name: nn.Linear(h, 1) for name in HEADS})

    def forward(self, tokens: Tensor, padding: Tensor) -> Tensor:
        # Token 0 is the contextual global state of the owning decision.
        x = self.project(tokens) + self.position.weight[:tokens.size(1)]
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=padding)
        pooled = self.norm(x[:, 0])
        return torch.cat([head(pooled) for head in self.heads.values()], dim=1)


class MapPolicyModel(nn.Module):
    def __init__(self, vocabulary: EntityVocabulary, config: MapPolicyConfig | None = None):
        super().__init__()
        self.config = cfg = config or MapPolicyConfig()
        self.state_encoder = TokenEncoder(EntityEncoderConfig(
            len(vocabulary), cfg.state_hidden_size, cfg.state_layers, cfg.state_attention_heads,
            cfg.state_ffn_dimension, cfg.state_pre_layer_norm, cfg.state_dropout), MAP_FIELDS)
        self.state_encoder.raw_state[[7, 11, 12]] = True  # HP fraction, preplan flag, act index
        self.gnn = ReverseDAGGNN.from_vocabulary(vocabulary, cfg.gnn_hidden_size,
                                               content_embedding=self.state_encoder.content_embedding)
        self.fuse = nn.Linear(cfg.gnn_hidden_size, cfg.state_hidden_size)
        self.path_transformer = PathTransformer(cfg)
        self._rollout_cache = RolloutTopologyCache(self.gnn, max_maps=cfg.topology_cache_size)
        self._rules: OrderedDict[tuple, PlanningRules] = OrderedDict()
        self._graphs = None

    def enable_cuda_graphs(self):
        self._graphs = MapScoreGraphs(next(self.parameters()).device)

    def encode(self, states: Sequence[MapState], parameter_version: int | None = None) -> Tensor:
        if parameter_version is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("Only frozen inference may use the topology cache")
        device = next(self.parameters()).device
        batch, _ = pack_states([s.tokens for s in states], MAP_FIELDS, device)
        graphs = dict.fromkeys(s.topology for s in states)
        vectors = (self.gnn.encode_many(graphs) if parameter_version is None else
                   self._rollout_cache.get_many(graphs, parameter_version=parameter_version))
        indices = [i * batch.valid.size(1) + offset for i, s in enumerate(states) for offset in s.node_offsets]
        features = self.fuse(torch.cat([vectors[s.topology].values for s in states]))
        encoded, _ = self.state_encoder(batch, extra_rows=(torch.tensor(indices, device=device), features))
        return encoded

    def score_paths(self, encoded: Tensor, states: Sequence[MapState],
                    candidates: Sequence[tuple[int, tuple[NodeId, ...]]]) -> Tensor:
        """Flat work queue of (state index, complete path), packed once per wave."""
        width = max(len(path) for _, path in candidates) + 1
        if width > self.config.path_max_length + 1:
            raise ValueError("Path too long")
        indices = np.full((len(candidates), width), -1, dtype=np.int64)
        for row, (owner, path) in enumerate(candidates):
            state = states[owner]
            if not path or path[-1] != state.boss:
                raise ValueError("Expected a complete path ending at the final boss")
            base = owner * encoded.size(1)
            indices[row, 0] = base
            indices[row, 1:len(path)+1] = [base + state.node_offsets[i] for i in state.topology.rows_for(path)]
        logits = []
        for rows in torch.as_tensor(indices, device=encoded.device).split(self.config.path_batch_size):
            inputs = (encoded.flatten(0, 1)[rows.clamp_min(0)], rows < 0)
            if self._graphs is not None and not self.training and not torch.is_grad_enabled():
                result = self._graphs.run(lambda args: self.path_transformer(*args), inputs).clone()
            else:
                result = self.path_transformer(*inputs)
            logits.append(result)
        return torch.cat(logits)

    def forward(self, states: Sequence[MapState], paths: Sequence[tuple[NodeId, ...]]) -> Tensor:
        if len(states) != len(paths):
            raise ValueError("One adopted path per training state")
        return self.score_paths(self.encode(states), states, list(enumerate(paths)))

    def _search(self, state: MapState, rng: Random) -> PathSearch:
        key = (state.topology, state.boss, bool(state.boots))
        if key not in self._rules:
            self._rules[key] = PlanningRules(*key)
            if len(self._rules) > self.config.topology_cache_size:
                self._rules.popitem(last=False)
        self._rules.move_to_end(key)
        rules = self._rules[key]
        first = rules.first(state.current, state.legal, state.boots, self.config.path_max_length)
        return PathSearch(rules, first, rng, self.config.exploration)

    @torch.no_grad()
    def plan(self, observations: Sequence[Obs], *, topologies: Sequence[MapTopology] | None = None,
             parameter_version: int = 0, generators: Sequence[torch.Generator] | None = None) -> tuple[MapPlan, ...]:
        if not observations:
            return ()
        cfg = self.config
        states = [MapState.from_frame(obs, graph) for obs, graph in
                  zip(observations, topologies if topologies is not None else [None]*len(observations), strict=True)]
        encoded = self.encode(states, parameter_version)
        seeds = ([torch.randint(2**32, (), generator=g, dtype=torch.long).item() for g in generators]
                 if generators is not None else [0] * len(states))
        searches = [self._search(s, Random(seed)) for s, seed in zip(states, seeds, strict=True)]
        first_heads = [min(s.act, 2) if cfg.objective == "remaining_mean" else 2 for s in states]
        best = [None] * len(states)
        while True:
            pending = []
            for i, search in enumerate(searches):
                for _ in range(min(cfg.search_batch_size, cfg.search_budget - search.root.visits)):
                    task = search.reserve()
                    if task is None:
                        break
                    pending.append((i, task))
            if not pending:
                break
            logits = self.score_paths(encoded, states, [(i, t.path) for i, t in pending])
            for (i, task), probs in zip(pending, logits.float().sigmoid().tolist(), strict=True):
                remaining = probs[first_heads[i]:]
                value = sum(remaining) / len(remaining)
                if not isfinite(value):
                    raise FloatingPointError("Non-finite Map value")
                task.backup(value)
                if best[i] is None or value > best[i][0]:
                    best[i] = (value, task.path, tuple(probs))

        plans = []
        for i, (_, ids, probs) in enumerate(best):
            search = searches[i]
            path = PlannedPath(ids, tuple(search.rules.nodes[n].node_type_id for n in ids))
            plans.append(MapPlan(states[i], path, probs, search.root.visits, first_heads[i], parameter_version))
        return tuple(plans)

"""从公开观测独立构建战斗和资源策略与价值网络。"""
from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from sts2env.protocol import (
    PUBLIC_CAND_FEATS, TOK_FEATS, TOK_INTS,
    ActionKind, DecisionKind, Obs, TokenKind, Zone,
)
from .path_features import add_candidate_paths


@dataclass(frozen=True)
class EntityEncoderConfig:
    vocab_size: int
    hidden_size: int
    transformer_layers: int
    attention_heads: int
    ffn_dimension: int
    pre_layer_norm: bool
    dropout: float


@dataclass(frozen=True)
class EntityModelConfig(EntityEncoderConfig):
    policy_hidden_size: int
    critic_hidden_size: int
    strategic_path_length: int
    strategic_path_conditioning: bool = True


@dataclass(frozen=True)
class GameStateBatch:
    entity_ints: Tensor
    entity_numbers: Tensor
    entity_mask: Tensor
    decisions: Tensor
    boss_ids: Tensor


@dataclass(frozen=True)
class EntityBatch(GameStateBatch):
    candidate_ints: Tensor
    candidate_numbers: Tensor
    candidate_mask: Tensor
    path_rows: Tensor | None = None
    path_types: Tensor | None = None


@dataclass(frozen=True)
class StrategicPath:
    """[B, L] 的 MAPNODE 内容 ID 和布尔掩码。True 表示路径中有效的节点。"""

    node_type_ids: Tensor
    valid_mask: Tensor


@dataclass(frozen=True)
class EntityModelOutput:
    """分数和概率按原候选行排列。没有合法动作时，动作是 -1，对数概率与熵为 0。"""

    policy_logits: Tensor
    action_distribution: Tensor
    sampled_action: Tensor
    action_log_prob: Tensor
    entropy: Tensor
    state_value: Tensor


def collate_game_states(
    observations: Sequence[Obs], *, device: torch.device | str | None = None,
) -> GameStateBatch:
    """按本批最大实体数填充公开状态，保留帧内所属实体引用。"""
    if len(observations) == 0:
        raise ValueError("至少需要一帧观测")
    for obs in observations:
        obs._require_public()

    size = len(observations)
    n_entities = max(len(obs.tok_ints) for obs in observations)
    entities = np.zeros((size, n_entities, TOK_INTS), dtype=np.int64)
    entities[..., 3] = -1
    entity_numbers = np.zeros((size, n_entities, TOK_FEATS), dtype=np.float32)
    entity_mask = np.zeros((size, n_entities), dtype=bool)
    decisions = np.empty(size, dtype=np.int64)
    boss_ids = np.empty((size, 2), dtype=np.int64)
    for row, obs in enumerate(observations):
        n = len(obs.tok_ints)
        entities[row, :n] = obs.tok_ints
        entity_numbers[row, :n] = obs.tok_feats
        entity_mask[row, :n] = True
        decisions[row] = obs.decision
        boss_ids[row] = obs.bosses
        # 药水栏下标用于界面和诊断，模型以区域和内容 ID 识别药水。
        entity_numbers[row, np.flatnonzero(obs.tok_ints[:, 0] == TokenKind.POTION), 0] = 0
    return GameStateBatch(*(torch.as_tensor(array, device=device) for array in (
        entities, entity_numbers, entity_mask, decisions, boss_ids,
    )))


def collate_entity_observations(
    observations: Sequence[Obs], *, device: torch.device | str | None = None,
) -> EntityBatch:
    """按本批最大实体数和候选数填充，保留帧内引用与动作行号。"""
    state = collate_game_states(observations, device=device)
    size = len(observations)
    n_candidates = max(obs.num_actions for obs in observations)
    candidates = np.zeros((size, n_candidates, 4), dtype=np.int64)
    candidates[..., 1:3] = -1
    candidate_numbers = np.zeros((size, n_candidates, PUBLIC_CAND_FEATS), dtype=np.float32)
    candidate_mask = np.zeros((size, n_candidates), dtype=bool)
    path_parts = [(i, obs.map_paths.model_types) for i, obs in enumerate(observations) if obs.map_paths is not None]
    path_rows = path_types = None
    if path_parts:
        width = max(ids.shape[1] for _, ids in path_parts)
        path_rows = torch.as_tensor(np.concatenate([i * n_candidates + np.arange(len(ids)) for i, ids in path_parts]),
                                    device=device)
        path_types = torch.as_tensor(np.concatenate([np.pad(ids, ((0, 0), (0, width - ids.shape[1])))
                                                     for _, ids in path_parts]), device=device, dtype=torch.long)

    for row, obs in enumerate(observations):
        m = obs.num_actions
        candidates[row, :m] = obs.cand_ints[:, :4]
        candidate_numbers[row, :m] = obs.cand_feats[:, :PUBLIC_CAND_FEATS]
        candidate_mask[row, :m] = True
        # 卡包编号用于界面和诊断。
        bundle_rows = np.flatnonzero(obs.cand_ints[:, 0] == ActionKind.PICK_BUNDLE)
        candidate_numbers[row, bundle_rows, 0] = 0

    tensors = (torch.as_tensor(array, device=device) for array in (
        candidates, candidate_numbers, candidate_mask,
    ))
    return EntityBatch(state.entity_ints, state.entity_numbers, state.entity_mask, state.decisions, state.boss_ids,
                       *tensors, path_rows=path_rows, path_types=path_types)


def _scaled(numbers: Tensor, projection: nn.Linear) -> Tensor:
    normalized = numbers.sign() * numbers.abs().log1p()
    return projection(normalized.to(projection.weight.dtype))


def _references(entities: Tensor, rows: Tensor) -> Tensor:
    index = rows.clamp_min(0).unsqueeze(-1).expand(*rows.shape, entities.shape[-1])
    return entities.gather(1, index).masked_fill((rows < 0).unsqueeze(-1), 0)


class GameStateEntityEncoder(nn.Module):
    """Encode a public state once and read out its global entity."""

    def __init__(self, cfg: EntityEncoderConfig, *, strategic_path_length: int | None = None) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.content_embedding = nn.Embedding(cfg.vocab_size, d)
        self.entity_type_embedding = nn.Embedding(max(TokenKind) + 1, d)
        self.zone_embedding = nn.Embedding(max(Zone) + 1, d)
        self.decision_embedding = nn.Embedding(max(DecisionKind) + 1, d)
        self.entity_projection = nn.Linear(TOK_FEATS, d, bias=False)
        if strategic_path_length is not None:
            self.path_position_embedding = nn.Embedding(strategic_path_length, d)
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.attention_heads, dim_feedforward=cfg.ffn_dimension,
                dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=cfg.pre_layer_norm,
            )
            for _ in range(cfg.transformer_layers)
        )
        self.encoder_norm = nn.LayerNorm(d)

    def _optional_content(self, ids: Tensor) -> Tensor:
        return self.content_embedding(ids).masked_fill((ids == 0).unsqueeze(-1), 0)

    def forward(self, batch: GameStateBatch, extra: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        kind, content, zone, owner, auxiliary = batch.entity_ints.unbind(-1)
        entities = (self.content_embedding(content) + self._optional_content(auxiliary)
                    + self.entity_type_embedding(kind) + self.zone_embedding(zone)
                    + _scaled(batch.entity_numbers, self.entity_projection))

        # 将能力、意图等关联给所属实体。下标只用于寻址，关联记录也保留在注意力中。
        attached = batch.entity_mask & (owner >= 0)
        owner_index = owner.clamp_min(0).unsqueeze(-1).expand_as(entities)
        entities = entities.scatter_add(1, owner_index, entities.masked_fill(~attached.unsqueeze(-1), 0))

        global_row = (kind == TokenKind.GLOBAL) & batch.entity_mask
        state = self.decision_embedding(batch.decisions) + self._optional_content(batch.boss_ids).sum(dim=1)
        entities = entities + state.unsqueeze(1).masked_fill(~global_row.unsqueeze(-1), 0)

        valid = batch.entity_mask
        if extra is not None:
            tokens, mask = extra
            entities = torch.cat((entities, tokens), dim=1)
            valid = torch.cat((valid, mask), dim=1)

        for layer in self.encoder:
            entities = layer(entities, src_key_padding_mask=~valid)
        entities = self.encoder_norm(entities[:, :kind.shape[1]])
        context = entities.masked_fill(~global_row.unsqueeze(-1), 0).sum(dim=1)
        return entities, context


class _EntityModel(GameStateEntityEncoder):
    config_section: ClassVar[str]

    @classmethod
    def from_config(cls, path: str | Path) -> Self:
        return cls(cls._read_config(Path(path)))

    @classmethod
    def _read_config(cls, path: Path) -> EntityModelConfig:
        with path.open("rb") as file:
            config = tomllib.load(file)
        return EntityModelConfig(**(config["defaults"] | config.get(cls.config_section, {})))

    def __init__(self, config: EntityModelConfig | None = None) -> None:
        cfg = config or self._read_config(Path(__file__).with_suffix(".toml"))
        super().__init__(cfg, strategic_path_length=cfg.strategic_path_length)
        self.config = cfg
        d = cfg.hidden_size
        self.action_embedding = nn.Embedding(max(ActionKind) + 1, d)
        self.candidate_projection = nn.Linear(PUBLIC_CAND_FEATS, d, bias=False)
        self.policy_head = nn.Sequential(
            nn.Linear(4 * d, cfg.policy_hidden_size), nn.GELU(), nn.Linear(cfg.policy_hidden_size, 1),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(d, cfg.critic_hidden_size), nn.GELU(), nn.Linear(cfg.critic_hidden_size, 1),
        )

    def _encode(self, batch: EntityBatch, path: StrategicPath | None) -> tuple[Tensor, Tensor]:
        extra = None
        if path is not None and self.config.strategic_path_conditioning:
            ids, mask = path.node_type_ids, path.valid_mask
            rows = batch.entity_ints.shape[0]
            path_shape = (rows, self.config.strategic_path_length)
            if ids.shape not in (path_shape, (rows, 0)) or mask.shape != ids.shape:
                raise ValueError(f"战略路径和掩码的形状应为 {path_shape} 或空路径")
            if ids.dtype != torch.long or mask.dtype != torch.bool:
                raise ValueError("战略路径需要 int64 节点 ID 和布尔掩码")
            positions = torch.arange(ids.shape[1], device=ids.device)
            tokens = self.content_embedding(ids.masked_fill(~mask, 0)) + self.path_position_embedding(positions)
            extra = tokens, mask
        return super().forward(batch, extra)

    def score(self, batch: EntityBatch, strategic_path: StrategicPath | None = None) -> tuple[Tensor, Tensor]:
        entities, context = self._encode(batch, strategic_path)
        value = self.critic_head(context).squeeze(-1)

        action, source, target, content = batch.candidate_ints.unbind(-1)
        candidate = (self.action_embedding(action) + self._optional_content(content)
                     + _scaled(batch.candidate_numbers, self.candidate_projection))
        candidate = add_candidate_paths(candidate.flatten(0, 1), batch.path_rows, batch.path_types,
                                        self.content_embedding, self.path_position_embedding.weight).reshape_as(candidate)
        state = context.unsqueeze(1).expand_as(candidate)
        pairs = torch.cat((candidate, _references(entities, source), _references(entities, target), state), dim=-1)
        logits = self.policy_head(pairs).squeeze(-1).masked_fill(~batch.candidate_mask, -torch.inf)
        return logits, value

    def forward(self, batch: EntityBatch, strategic_path: StrategicPath | None = None, *,
                action_index: Tensor | None = None) -> EntityModelOutput:
        logits, value = self.score(batch, strategic_path)
        if logits.shape[1] == 0:
            return EntityModelOutput(logits, logits, torch.full_like(batch.decisions, -1),
                                     torch.zeros_like(value), torch.zeros_like(value), value)

        has_action = batch.candidate_mask.any(dim=1)
        # Categorical 需要至少一个有限分数。无动作行只输出价值与约定的空策略。
        distribution = Categorical(logits=logits.masked_fill(~has_action.unsqueeze(-1), 0))
        sampled = distribution.sample() if action_index is None else action_index.masked_fill(~has_action, 0)
        return EntityModelOutput(
            policy_logits=logits,
            action_distribution=distribution.probs.masked_fill(~batch.candidate_mask, 0),
            sampled_action=sampled.masked_fill(~has_action, -1),
            action_log_prob=distribution.log_prob(sampled).masked_fill(~has_action, 0),
            entropy=distribution.entropy().masked_fill(~has_action, 0),
            state_value=value,
        )


class CombatModel(_EntityModel):
    """战斗决策的策略与状态价值模型。"""

    config_section = "combat"


class ResourceModel(_EntityModel):
    """资源决策的策略与状态价值模型。"""

    config_section = "resource"

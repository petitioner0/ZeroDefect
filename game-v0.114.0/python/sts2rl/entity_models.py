"""Independent combat and resource policies over role-specific observations."""
from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from sts2env import ActionKind, DecisionKind, Obs

from .policy_observation import CombatObservation, ResourceObservation
from .policy_tokens import EntityEncoderConfig, StateTokens, StrategicPath, TokenEncoder, pack_states


COMBAT_FIELDS = dict(
    state=3, run=3, act=0, boss=0, creature=7, phase=1, power=2, impaled=2,
    attack_intent=2, status_intent=1, intent=0, stars=1, orb_capacity=1, arrows=2, orb=3,
    card=11, growth=1, known_draw=1, enchantment=2, affliction=1, customization=2, rider=0,
    relic=4, counter=1, relic_hp=2, potion=0, selection=4, hint=0, path=0,
)
RESOURCE_FIELDS = dict(
    state=6, act=0, boss=0, card=1, growth=1, enchantment=2, affliction=1, customization=2, rider=0,
    relic=3, counter=1, relic_hp=2, potion=0, selection=4, hint=0, path=0,
    reward_group=0, gold_reward=1, bundle=0, price=1, event_option=2, event_parameter=1,
    option=0, board=3, cell=2,
)


@dataclass(frozen=True)
class EntityModelConfig(EntityEncoderConfig):
    policy_hidden_size: int
    critic_hidden_size: int
    strategic_path_length: int
    strategic_path_conditioning: bool = True


@dataclass(frozen=True)
class EntityBatch:
    state: StateTokens
    action_kind: Tensor
    source: Tensor
    target: Tensor
    candidate_mask: Tensor


@dataclass(frozen=True)
class CombatBatch(EntityBatch):
    pass


@dataclass(frozen=True)
class ResourceBatch(EntityBatch):
    alternative_rows: Tensor
    alternative_ids: Tensor
    tool_rows: Tensor
    tool_ids: Tensor


@dataclass(frozen=True)
class EntityModelOutput:
    policy_logits: Tensor
    action_distribution: Tensor
    sampled_action: Tensor
    action_log_prob: Tensor
    entropy: Tensor
    state_value: Tensor


def _pack_candidates(
    observations: Sequence[CombatObservation | ResourceObservation], refs: Sequence[dict[int, int]],
    device: torch.device | str | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    width = max(len(obs.actions) for obs in observations)
    shapes = (len(observations), width)
    kinds = torch.zeros(shapes, dtype=torch.long)
    sources = torch.full(shapes, -1, dtype=torch.long)
    targets = torch.full(shapes, -1, dtype=torch.long)
    mask = torch.zeros(shapes, dtype=torch.bool)
    for b, (obs, lookup) in enumerate(zip(observations, refs, strict=True)):
        mask[b, :len(obs.actions)] = True
        kinds[b, :len(obs.actions)] = torch.tensor([a.kind for a in obs.actions], dtype=torch.long)
        sources[b, :len(obs.actions)] = torch.tensor([lookup[a.source] if a.source >= 0 else -1
                                                     for a in obs.actions], dtype=torch.long)
        targets[b, :len(obs.actions)] = torch.tensor([lookup[a.target] if a.target >= 0 else -1
                                                     for a in obs.actions], dtype=torch.long)
    return tuple(t.to(device=device) for t in (kinds, sources, targets, mask))


def collate_combat_observations(
    observations: Sequence[CombatObservation], *, device: torch.device | str | None = None,
) -> CombatBatch:
    rows = [(obs.state, *obs.resources, *obs.battle, *obs.selection, *obs.strategic_path) for obs in observations]
    state, refs = pack_states(rows, COMBAT_FIELDS, device)
    return CombatBatch(state, *_pack_candidates(observations, refs, device))


def collate_resource_observations(
    observations: Sequence[ResourceObservation], *, device: torch.device | str | None = None,
) -> ResourceBatch:
    rows = [(obs.state, *obs.inventory, *obs.page, *obs.strategic_path) for obs in observations]
    state, refs = pack_states(rows, RESOURCE_FIELDS, device)
    packed = _pack_candidates(observations, refs, device)
    width = packed[0].shape[1]
    alt_rows, alt_ids, tool_rows, tool_ids = [], [], [], []
    for b, obs in enumerate(observations):
        for i, action in enumerate(obs.actions):
            if action.content_id:
                alt_rows.append(b * width + i)
                alt_ids.append(action.content_id)
            if action.tool is not None:
                tool_rows.append(b * width + i)
                tool_ids.append(action.tool)
    parameters = (torch.tensor(values, dtype=torch.long, device=device)
                  for values in (alt_rows, alt_ids, tool_rows, tool_ids))
    return ResourceBatch(state, *packed, *parameters)


def collate_entity_observations(
    observations: Sequence[Obs], *, device: torch.device | str | None = None,
    paths: Sequence[tuple[int, ...]] | None = None,
) -> CombatBatch | ResourceBatch:
    """Project one role's public frames, including the exact path seen at each decision."""
    if not observations:
        raise ValueError("至少需要一个观测")
    frame = observations[0]
    paths = ((),) * len(observations) if paths is None else paths
    if frame.decision == DecisionKind.COMBAT or (frame.decision == DecisionKind.CARD_SELECT and frame.in_combat):
        return collate_combat_observations(
            [CombatObservation.from_frame(obs, path) for obs, path in zip(observations, paths, strict=True)], device=device)
    return collate_resource_observations(
        [ResourceObservation.from_frame(obs, path) for obs, path in zip(observations, paths, strict=True)], device=device)


class CombatEncoder(TokenEncoder):
    def __init__(self, cfg: EntityModelConfig) -> None:
        super().__init__(cfg, COMBAT_FIELDS, path_length=cfg.strategic_path_length, combat_cards=True)


class ResourceEncoder(TokenEncoder):
    def __init__(self, cfg: EntityModelConfig) -> None:
        super().__init__(cfg, RESOURCE_FIELDS, path_length=cfg.strategic_path_length)


def _references(entities: Tensor, rows: Tensor) -> Tensor:
    index = rows.clamp_min(0).unsqueeze(-1).expand(*rows.shape, entities.shape[-1])
    return entities.gather(1, index).masked_fill((rows < 0).unsqueeze(-1), 0)


class _EntityPolicy(nn.Module):
    config_section: ClassVar[str]
    encoder_type: ClassVar[type[TokenEncoder]]
    batch_type: ClassVar[type[EntityBatch]]

    @classmethod
    def from_config(cls, path: str | Path) -> Self:
        return cls(cls._read_config(Path(path)))

    @classmethod
    def _read_config(cls, path: Path) -> EntityModelConfig:
        with path.open("rb") as file:
            config = tomllib.load(file)
        return EntityModelConfig(**(config["defaults"] | config.get(cls.config_section, {})))

    def __init__(self, config: EntityModelConfig | None = None) -> None:
        super().__init__()
        cfg = config or self._read_config(Path(__file__).with_suffix(".toml"))
        self.config = cfg
        self.encoder = self.encoder_type(cfg)
        d = cfg.hidden_size
        self.action_embedding = nn.Embedding(max(ActionKind) + 1, d, padding_idx=0)
        self.policy_head = nn.Sequential(nn.Linear(4 * d, cfg.policy_hidden_size), nn.GELU(),
                                         nn.Linear(cfg.policy_hidden_size, 1))
        self.critic_head = nn.Sequential(nn.Linear(d, cfg.critic_hidden_size), nn.GELU(),
                                         nn.Linear(cfg.critic_hidden_size, 1))

    def _actions(self, batch: EntityBatch) -> Tensor:
        return self.action_embedding(batch.action_kind)

    def score(self, batch: EntityBatch, strategic_path: StrategicPath | None = None) -> tuple[Tensor, Tensor]:
        if not isinstance(batch, self.batch_type):
            raise TypeError(f"{type(self).__name__} 需要 {self.batch_type.__name__}")
        entities, context = self.encoder(batch.state, strategic_path if self.config.strategic_path_conditioning else None)
        action = self._actions(batch)
        features = torch.cat((action, _references(entities, batch.source), _references(entities, batch.target),
                              context.unsqueeze(1).expand_as(action)), dim=-1)
        logits = self.policy_head(features).squeeze(-1).float().masked_fill(~batch.candidate_mask, -torch.inf)
        value = self.critic_head(context).squeeze(-1)
        return logits, value

    def forward(self, batch: EntityBatch, strategic_path: StrategicPath | None = None, *,
                action_index: Tensor | None = None) -> EntityModelOutput:
        logits, value = self.score(batch, strategic_path)
        if logits.shape[1] == 0:
            empty = batch.action_kind.new_full((len(value),), -1)
            return EntityModelOutput(logits, logits, empty,
                                     torch.zeros_like(value), torch.zeros_like(value), value)
        has_action = batch.candidate_mask.any(dim=1)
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


class CombatModel(_EntityPolicy):
    config_section = "combat"
    encoder_type = CombatEncoder
    batch_type = CombatBatch


class ResourceModel(_EntityPolicy):
    config_section = "resource"
    encoder_type = ResourceEncoder
    batch_type = ResourceBatch

    def __init__(self, config: EntityModelConfig | None = None) -> None:
        super().__init__(config)
        self.tool_embedding = nn.Embedding(2, self.config.hidden_size)

    def _actions(self, batch: ResourceBatch) -> Tensor:
        actions = super()._actions(batch)
        flat = actions.flatten(0, 1).index_add(0, batch.alternative_rows,
                                               self.encoder.content_embedding(batch.alternative_ids))
        flat = flat.index_add(0, batch.tool_rows, self.tool_embedding(batch.tool_ids))
        return flat.reshape_as(actions)

"""Bounded Combat-only replay and positive-return self-imitation updates."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from math import isfinite
from zlib import compress, decompress

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical
from sts2env import Obs

from .decision_router import ModelRole
from .entity_models import CombatModel, collate_entity_observations
from .precision import network_precision
from .routed_rollout import EpisodeTrajectory, PathContext, PolicyVersions, RolloutStep, collate_path_contexts, validate_recorded_actions
from .terminal_reward import GameResult, TerminalReward


@dataclass(frozen=True)
class CombatSILConfig:
    loss_coefficient: float = 0.1
    value_loss_coefficient: float = 0.1
    replay_batch_size: int = 64
    buffer_capacity: int = 4096
    replay_update_ratio: float = 0.25
    max_sample_age: int = 8
    enable: bool = True
    reset_interval_steps: int = 1_000_000

    def __post_init__(self) -> None:
        for coefficient in (self.loss_coefficient, self.value_loss_coefficient, self.replay_update_ratio):
            if not isfinite(coefficient) or coefficient < 0:
                raise ValueError("SIL 系数与更新比例必须为有限非负数")
        if self.replay_batch_size < 1 or self.buffer_capacity < 1 or self.max_sample_age < 0:
            raise ValueError("SIL 小批与容量必须为正数，最大样本年龄必须为非负数")
        if type(self.reset_interval_steps) is not int or self.reset_interval_steps < 0:
            raise ValueError("SIL 清空间隔必须为非负整数")

    @property
    def enabled(self) -> bool:
        return self.enable and self.loss_coefficient > 0 and self.replay_update_ratio > 0


@dataclass(frozen=True)
class CombatExperience:
    step: RolloutStep
    terminal_reward: TerminalReward
    historical_return: float
    group_rank: int
    collected_iteration: int

    def age_at(self, iteration: int) -> int:
        return iteration - self.collected_iteration


class CombatReplayBuffer:
    def __init__(self, config: CombatSILConfig) -> None:
        self.config = config
        self._samples: deque[CombatExperience] = deque(maxlen=config.buffer_capacity)

    def __len__(self) -> int:
        return len(self._samples)

    def clear(self) -> None:
        self._samples.clear()

    @property
    def observation_bytes_estimate(self) -> int:
        return sum(sample.step.observation.wire_bytes + len(sample.step.candidate_mask) for sample in self._samples)

    def historical(self, iteration: int) -> tuple[CombatExperience, ...]:
        return tuple(sample for sample in self._samples if 0 < sample.age_at(iteration) <= self.config.max_sample_age)

    def record(self, episodes: Sequence[EpisodeTrajectory], *, iteration: int) -> None:
        """Commit complete games after training; the current iteration cannot replay them."""
        samples = deque(self.historical(iteration), maxlen=self.config.buffer_capacity)
        for episode in episodes:
            terminal = episode.terminal_reward
            if terminal is None or episode.termination != "game_over":
                raise ValueError("Combat SIL 回放需要完整游戏的终局奖励")
            rank = 1 + sum(result.rank_key > terminal.result.rank_key for result in terminal.group_results)
            historical_return = 0.0
            returns = []
            for step in reversed(episode.steps):
                historical_return = step.reward + step.gamma * (not step.terminated) * historical_return
                if step.model == ModelRole.COMBAT:
                    returns.append((step, historical_return))
            for step, historical_return in reversed(returns):
                samples.append(CombatExperience(step, terminal, historical_return, rank, iteration))
        self._samples = samples

    def state_dict(self) -> dict:
        outcomes = {}
        samples = []
        for sample in self._samples:
            step = sample.step
            if step.episode_id not in outcomes:
                outcomes[step.episode_id] = asdict(sample.terminal_reward)
            obs = step.observation
            arrays = (obs.header, obs.tok_ints, obs.tok_feats, obs.cand_ints, obs.cand_feats[:, :3])
            shapes = tuple((array.shape, array.dtype.str) for array in arrays)
            payload = compress(b"".join(array.tobytes() for array in arrays), level=1)
            samples.append((step.episode_id, shapes, payload, obs.wire_bytes, step.strategic_path.node_type_ids,
                            step.strategic_path.valid_mask, bytes(step.candidate_mask), step.action_index,
                            step.old_log_prob, step.old_value, step.environment_step, step.model_step, step.policy_version,
                            sample.historical_return, sample.group_rank, sample.collected_iteration))
        return {"outcomes": outcomes, "samples": samples}

    def load_state_dict(self, state: dict) -> None:
        outcomes = {}
        for episode_id, record in state["outcomes"].items():
            outcome = record | {"result": GameResult(**record["result"]),
                                "group_results": tuple(GameResult(**r) for r in record["group_results"]),
                                "policy_versions": PolicyVersions(**record["policy_versions"])}
            outcomes[episode_id] = TerminalReward(**outcome)
        samples = deque(maxlen=self.config.buffer_capacity)
        for (episode_id, shapes, packed, wire_bytes, ids, mask, candidates, action, log_prob, value,
             env_step, model_step, version, historical_return, rank, iteration) in state["samples"]:
            payload = decompress(packed)
            offset = 0
            arrays = []
            for shape, dtype in shapes:
                count = int(np.prod(shape))
                array = np.frombuffer(payload, dtype=dtype, count=count, offset=offset).reshape(shape)
                arrays.append(array)
                offset += array.nbytes
            header, tok_ints, tok_feats, cand_ints, cand_feats = arrays
            obs = Obs(header, tok_ints, tok_feats, np.broadcast_to(np.float32(0), (len(tok_ints), 2)),
                      cand_ints, cand_feats, wire_bytes=wire_bytes)
            step = RolloutStep(obs, PathContext(ids, mask), candidates, action, log_prob, value, ModelRole.COMBAT,
                               episode_id, env_step, model_step, version)
            samples.append(CombatExperience(step, outcomes[episode_id], historical_return, rank, iteration))
        self._samples = samples


@dataclass(frozen=True)
class SILUpdateStats:
    batches: int = 0
    updates: int = 0
    positive_fraction: float | None = None
    policy_loss: float | None = None
    value_loss: float | None = None
    sampled_ages: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CombatSILStats:
    replay: SILUpdateStats
    buffer_size: int
    expired_samples: int
    historical_ages: dict[int, int]
    historical_final_floors: dict[int, int]
    previous_final_floors: dict[int, int]
    current_final_floors: dict[int, int]
    buffer_observation_bytes_estimate: int = 0
    reset_at_training_steps: int | None = None


def sil_losses(log_prob: Tensor, value: Tensor, historical_return: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    positive_error = (historical_return - value).clamp_min(0)
    policy_loss = -(positive_error.detach() * log_prob).mean()
    value_loss = 0.5 * positive_error.square().mean()
    return policy_loss, value_loss, positive_error.detach() > 0


@torch.enable_grad()
def update_combat_sil(model: CombatModel, optimizer: torch.optim.Adam, historical: Sequence[CombatExperience],
                      config: CombatSILConfig, *, batches: int, iteration: int, rng: np.random.Generator,
                      max_grad_norm: float, bf16: bool = False) -> SILUpdateStats:
    if not historical or batches == 0 or not config.enabled:
        return SILUpdateStats()

    model.eval()
    device = next(model.parameters()).device
    batch_size = min(config.replay_batch_size, len(historical))
    ages: Counter[int] = Counter()
    updates = positive = 0
    policy_sum = value_sum = 0.0
    for _ in range(batches):
        samples = [historical[i] for i in rng.choice(len(historical), size=batch_size, replace=False)]
        steps = [sample.step for sample in samples]
        inputs = collate_entity_observations([step.observation for step in steps], device=device)
        path = (collate_path_contexts([step.strategic_path for step in steps], model.config.strategic_path_length, device)
                if model.config.strategic_path_conditioning else None)
        validate_recorded_actions(steps, inputs.candidate_mask)
        actions = torch.tensor([step.action_index for step in steps], device=device)
        returns = torch.tensor([sample.historical_return for sample in samples], device=device, dtype=torch.float32)
        with network_precision(device, bf16):
            logits, values = model.score(inputs, path)
        log_prob = Categorical(logits=logits.float()).log_prob(actions)
        policy_loss, value_loss, active = sil_losses(log_prob, values.float(), returns)
        policy_scalar, value_scalar, count = torch.stack((policy_loss.detach(), value_loss.detach(), active.sum())).tolist()
        if not (isfinite(policy_scalar) and isfinite(value_scalar)):
            raise FloatingPointError("Combat SIL 损失出现非有限值")
        ages.update(sample.age_at(iteration) for sample in samples)
        positive += int(count)
        policy_sum += policy_scalar
        value_sum += value_scalar
        if count == 0:
            continue

        loss = policy_loss
        if config.value_loss_coefficient > 0:
            loss = loss + config.value_loss_coefficient * value_loss
        optimizer.zero_grad(set_to_none=True)
        (config.loss_coefficient * loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        updates += 1

    return SILUpdateStats(batches=batches, updates=updates, positive_fraction=positive / (batches * batch_size),
                          policy_loss=policy_sum / batches,
                          value_loss=value_sum / batches if config.value_loss_coefficient > 0 else None,
                          sampled_ages=dict(ages))

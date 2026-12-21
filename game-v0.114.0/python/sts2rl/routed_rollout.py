"""Collect whole episodes with two versioned policies and replay their PPO inputs."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import log, log1p
from random import Random
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

from sts2env import ActionKind, DecisionKind, EngineError, Obs, VecEnv
from sts2env.protocol import FORMAT_VERSION

from .decision_router import ModelRole, route_decision
from .entity_models import CombatModel, EntityBatch, ResourceModel, collate_entity_observations
from .policy_observation import CARD_REWARD_SKIP_ID
from .terminal_reward import TerminalReward
from .precision import network_precision


PolicyModel = CombatModel | ResourceModel


def model_role(model: PolicyModel) -> ModelRole:
    if isinstance(model, CombatModel):
        return ModelRole.COMBAT
    return ModelRole.RESOURCE


@dataclass(frozen=True)
class PolicyVersions:
    combat: int
    resource: int

    def __getitem__(self, model: ModelRole) -> int:
        return getattr(self, model.value)


@dataclass(frozen=True, init=False)
class RolloutPolicies:
    """Capture together at publication, between optimizer steps on the source models."""

    versions: PolicyVersions
    _models: dict[ModelRole, PolicyModel] = field(repr=False, compare=False)
    environment_discounts: dict[ModelRole, tuple[float, float]]

    def __init__(self, combat: CombatModel, resource: ResourceModel,
                 versions: PolicyVersions, *, device: torch.device | str | None = None,
                 environment_discounts: dict[ModelRole, tuple[float, float]] | None = None,
                 previous: RolloutPolicies | None = None) -> None:
        models = {ModelRole.COMBAT: combat, ModelRole.RESOURCE: resource}
        object.__setattr__(self, "versions", versions)
        object.__setattr__(self, "environment_discounts", dict(environment_discounts) if environment_discounts is not None
                           else {role: (1.0, 0.99) for role in ModelRole})
        frozen = {}
        for role, model in models.items():
            if previous is not None and previous.versions[role] == versions[role]:
                frozen[role] = previous._models[role]
                continue
            frozen[role] = deepcopy(model).to(device=device).eval().requires_grad_(False)
        object.__setattr__(self, "_models", frozen)


@dataclass(frozen=True)
class RolloutStep:
    observation: Obs
    candidate_mask: bytes | tuple[bool, ...]  # original frame order, before batch padding
    action_index: int
    old_log_prob: float
    old_value: float
    model: ModelRole
    episode_id: str
    environment_step: int
    model_step: int
    policy_version: int
    reward: float = 0.0
    gamma: float = 1.0
    gae_lambda: float = 0.99
    terminated: bool = False
    battle_ended: bool = False

    @property
    def candidates(self) -> tuple:
        return self.observation.actions


@dataclass(frozen=True)
class EpisodeTrajectory:
    episode_id: str
    steps: tuple[RolloutStep, ...]
    final_observation: Obs | None
    termination: str  # game_over, stuck, step_limit, engine_error
    error: str | None = None
    terminal_reward: TerminalReward | None = None
    bootstrap_value: float | None = None
    act2_combat_wins: int = 0
    card_reward_pick_to_skip_probability: float = 0.0
    bootstrap_role: ModelRole | None = None

    def for_model(self, model: ModelRole) -> tuple[RolloutStep, ...]:
        return tuple(step for step in self.steps if step.model == model)


@dataclass(frozen=True)
class RolloutBatch:
    versions: PolicyVersions
    episodes: tuple[EpisodeTrajectory, ...]


@dataclass(frozen=True)
class RolloutOptions:
    infer_wait_ms: float = 0.0
    max_inference_batch: int = 64
    bf16: bool = False
    card_reward_pick_to_skip_probability: float = 0.0
    card_reward_pick_to_skip_choices: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.infer_wait_ms < 0 or self.max_inference_batch < 1:
            raise ValueError("推理等待不能为负，推理批容量必须为正")
        probabilities = (self.card_reward_pick_to_skip_probability, *self.card_reward_pick_to_skip_choices)
        if any(not 0 <= probability <= 1 for probability in probabilities):
            raise ValueError("抓牌改跳过的概率必须在 [0, 1] 内")

    @property
    def card_reward_skip_enabled(self) -> bool:
        return any(self.card_reward_pick_to_skip_choices or (self.card_reward_pick_to_skip_probability,))

    def draw_card_reward_skip_probability(self, seed: int) -> float:
        if self.card_reward_pick_to_skip_choices:
            return Random(f"card reward skip:{seed}").choice(self.card_reward_pick_to_skip_choices)
        return self.card_reward_pick_to_skip_probability


@dataclass
class RolloutProfile:
    seconds: float = 0.0
    python_cpu_seconds: float = 0.0
    engine_cpu_seconds: float | None = None
    ipc_wait_seconds: float = 0.0
    request_send_seconds: float = 0.0
    decode_seconds: float = 0.0
    collate_seconds: float = 0.0
    forward_seconds: float = 0.0
    sampling_seconds: float = 0.0
    wire_bytes: int = 0
    rollout_buffer_bytes_estimate: int = 0
    interactions: int = 0
    frames: int = 0
    live_slots_peak: int = 0
    gnn_cache_hits: int = 0
    gnn_cache_misses: int = 0
    batch_rows: dict[str, int] = field(default_factory=dict)
    batch_counts: dict[str, int] = field(default_factory=dict)
    batch_max: dict[str, int] = field(default_factory=dict)
    card_reward_picks_eligible_for_skip: int = 0
    card_reward_forced_skips: int = 0


@dataclass
class _Episode:
    policy_rng: torch.Generator = field(repr=False)
    card_reward_pick_to_skip_probability: float = 0.0
    episode_id: str = field(default_factory=lambda: uuid4().hex)
    evaluation_only: bool = False
    steps: list[RolloutStep] = field(default_factory=list)
    counts: dict[ModelRole, int] = field(default_factory=lambda: defaultdict(int))
    observation: Obs | None = None
    pending: RolloutStep | None = None
    environment_steps: int = 0
    act2_combat_wins: int = 0

    def record(self, step: RolloutStep) -> None:
        if not self.evaluation_only or step.model == ModelRole.RESOURCE:
            self.steps.append(step)
        self.counts[step.model] += 1

    def receive(self, obs: Obs) -> None:
        step = self.pending
        if step is not None:
            terminated = obs.done and not obs.stuck
            combat_wins = obs.combats_won - step.observation.combats_won
            if step.observation.act == 1:
                self.act2_combat_wins += combat_wins
            # A win can lead straight into another fight before the next decision.
            battle_ended = step.observation.in_combat and (
                terminated or not obs.in_combat or combat_wins != 0
            )
            self.record(replace(step, terminated=terminated, battle_ended=battle_ended))
            self.environment_steps += 1
            self.pending = None
        self.observation = obs

    def finish(self, termination: str, error: str | None = None, *,
               bootstrap_value: float | None = None, bootstrap_role: ModelRole | None = None) -> EpisodeTrajectory:
        return EpisodeTrajectory(self.episode_id, tuple(self.steps), self.observation, termination, error,
                                 bootstrap_value=bootstrap_value, bootstrap_role=bootstrap_role, act2_combat_wins=self.act2_combat_wins,
                                 card_reward_pick_to_skip_probability=self.card_reward_pick_to_skip_probability)


def policy_sampling_seeds(count: int, seed: int | None = None) -> tuple[int, ...]:
    """Allocate distinct CPU generator seeds independently of any game seed."""
    return tuple(Random(seed).sample(range(2**32), count))


class RoutedRolloutCollector:
    """Refill free engine slots and coalesce ready frames by their sole owner."""

    def __init__(self, env: VecEnv, options: RolloutOptions = RolloutOptions()) -> None:
        self.env = env
        self.options = options
        self.profile = RolloutProfile()

    def _bootstrap(self, obs: Obs, policies: RolloutPolicies, role: ModelRole) -> float:
        model = policies._models[role]
        device = next(model.parameters()).device
        with network_precision(device, self.options.bf16):
            _, value = model.score(collate_entity_observations([obs], device=device))
        return value.item()

    def _sample_action(self, obs: Obs, log_probs: Tensor, generator: torch.Generator,
                       probability: float) -> tuple[int, float]:
        action = torch.multinomial(log_probs.exp(), 1, generator=generator).item()
        if obs.decision != DecisionKind.CARD_REWARD or not (probability or self.options.card_reward_pick_to_skip_choices):
            return action, log_probs[action].item()
        candidates = obs.cand_ints[:obs.num_actions]
        kinds = candidates[:, 0]
        skip_rows = np.flatnonzero((kinds == ActionKind.CARD_REWARD_ALT) & (candidates[:, 3] == CARD_REWARD_SKIP_ID))
        if not skip_rows.size:
            return action, log_probs[action].item()
        skip = int(skip_rows[0])
        picks = kinds == ActionKind.PICK_CARD_REWARD
        if picks[action]:
            self.profile.card_reward_picks_eligible_for_skip += 1
            if probability == 0 or torch.rand((), generator=generator).item() >= probability:
                return action, log_probs[action].item() + log1p(-probability)
            self.profile.card_reward_forced_skips += 1
            action = skip
        if action == skip and probability:
            # The executed skip receives mass from the original skip and overridden picks.
            redirected = log_probs[picks].logsumexp(0) + log(probability)
            return skip, torch.logaddexp(log_probs[skip], redirected).item()
        return action, log_probs[action].item()

    @torch.inference_mode()
    def collect(self, requests: Sequence[dict], policies: RolloutPolicies, *,
                max_steps: int | None = None, policy_seeds: Sequence[int] | None = None,
                card_reward_skip_probabilities: Sequence[float] | None = None,
                evaluation_sink: Callable[[int, EpisodeTrajectory], None] | None = None) -> RolloutBatch:
        """A streaming evaluator receives resource steps and outcomes as games finish."""
        if not requests or not len(self.env) or self.env.pending:
            raise ValueError("采样需要空闲的 VecEnv 和至少一个请求")
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps 必须为正数")

        seeds = policy_sampling_seeds(len(requests)) if policy_seeds is None else tuple(policy_seeds)
        if len(seeds) != len(requests) or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("每条轨迹需要一个不同的 32 位无符号策略采样种子")
        skip_probabilities = (tuple(self.options.draw_card_reward_skip_probability(seed) for seed in seeds)
                              if card_reward_skip_probabilities is None else tuple(card_reward_skip_probabilities))
        if len(skip_probabilities) != len(requests) or any(not 0 <= probability <= 1 for probability in skip_probabilities):
            raise ValueError("每条轨迹的抓牌改跳过概率必须在 [0, 1] 内")
        self.profile = profile = RolloutProfile()
        started, cpu_started = perf_counter(), process_time()
        decode_started = self.env.decode_seconds
        send_started = self.env.send_seconds
        engine_started = self.env.cpu_seconds()
        jobs = iter(range(len(requests)))
        active: dict[int, tuple[int, _Episode]] = {}
        finished: dict[int, EpisodeTrajectory] = {}
        cache = policies._models[ModelRole.RESOURCE].encoder.topology_cache
        cache_hits, cache_misses = cache.hits, cache.misses

        def finish(index, trajectory):
            if evaluation_sink is None:
                finished[index] = trajectory
            else:
                evaluation_sink(index, trajectory)

        def reset_slot(slot: int) -> None:
            index = next(jobs, None)
            if index is None:
                return
            request = requests[index]
            active[slot] = (index, _Episode(torch.Generator(device="cpu").manual_seed(seeds[index]),
                                            skip_probabilities[index], evaluation_only=evaluation_sink is not None))
            reset = {"auto_gold": False, "auto_relics": False} | request
            self.env.send(slot, dict(reset, op="reset", obs_format=FORMAT_VERSION, auto_single=False))

        for slot in range(min(len(self.env), len(requests))):
            reset_slot(slot)
        profile.live_slots_peak = len(active)
        while self.env.pending:
            ready: dict[ModelRole, list[tuple[int, Obs]]] = {role: [] for role in ModelRole}
            waiting = perf_counter()
            responses = self.env.recv_ready()
            if self.options.infer_wait_ms and len(responses) < self.options.max_inference_batch:
                deadline = perf_counter() + self.options.infer_wait_ms / 1000
                while self.env.pending and len(responses) < self.options.max_inference_batch:
                    remaining = deadline - perf_counter()
                    if remaining <= 0 or not (more := self.env.recv_ready(timeout=remaining)):
                        break
                    responses.extend(more)
            profile.ipc_wait_seconds += perf_counter() - waiting
            for slot, response in responses:
                index, episode = active[slot]
                if isinstance(response, EngineError):
                    finish(index, episode.finish("engine_error", str(response)))
                    del active[slot]
                    reset_slot(slot)
                    continue
                profile.frames += 1
                profile.wire_bytes += response.wire_bytes
                profile.interactions += episode.pending is not None
                episode.receive(response)
                if response.done:
                    finish(index, episode.finish("game_over"))
                elif response.stuck:
                    finish(index, episode.finish("stuck"))
                elif max_steps is not None and episode.environment_steps >= max_steps:
                    role = route_decision(response)
                    finish(index, episode.finish("step_limit", bootstrap_role=role,
                                                 bootstrap_value=self._bootstrap(response, policies, role)))
                else:
                    ready[route_decision(response)].append((slot, response))
                    continue
                del active[slot]
                reset_slot(slot)

            for role, frames in ready.items():
                if not frames:
                    continue
                cap = self.options.max_inference_batch
                if len(frames) > cap:
                    frames.sort(key=lambda pair: (pair[1].num_actions, len(pair[1].tok_ints)))
                model = policies._models[role]
                version = policies.versions[role]
                gamma, lam = policies.environment_discounts[role]
                device = next(model.parameters()).device
                for start in range(0, len(frames), cap):
                    slots, observations = zip(*frames[start:start + cap])
                    episodes = [active[slot][1] for slot in slots]
                    key = role.value
                    profile.batch_rows[key] = profile.batch_rows.get(key, 0) + len(slots)
                    profile.batch_counts[key] = profile.batch_counts.get(key, 0) + 1
                    profile.batch_max[key] = max(profile.batch_max.get(key, 0), len(slots))
                    began = perf_counter()
                    batch = collate_entity_observations(observations, device=device)
                    profile.collate_seconds += perf_counter() - began
                    began = perf_counter()
                    with network_precision(device, self.options.bf16):
                        logits, values = model.score(batch)
                    log_probs = logits.float().log_softmax(-1).cpu()
                    values = values.float().tolist()
                    profile.forward_seconds += perf_counter() - began
                    began = perf_counter()
                    for row, (slot, obs, episode, value) in enumerate(zip(slots, observations, episodes, values, strict=True)):
                        row_log_probs = log_probs[row, :obs.num_actions]
                        action, action_log_prob = self._sample_action(
                            obs, row_log_probs, episode.policy_rng, episode.card_reward_pick_to_skip_probability)
                        episode.pending = RolloutStep(
                            obs, b"\x01" * obs.num_actions, action, action_log_prob, value, role,
                            episode.episode_id, obs.steps, episode.counts[role], version, gamma=gamma, gae_lambda=lam,
                        )
                        self.env.send_step(slot, action)
                    profile.sampling_seconds += perf_counter() - began

        profile.seconds = perf_counter() - started
        profile.python_cpu_seconds = process_time() - cpu_started
        profile.decode_seconds = self.env.decode_seconds - decode_started
        profile.request_send_seconds = self.env.send_seconds - send_started
        engine_finished = self.env.cpu_seconds()
        if engine_started is not None and engine_finished is not None:
            profile.engine_cpu_seconds = max(0.0, engine_finished - engine_started)
        profile.rollout_buffer_bytes_estimate = profile.wire_bytes + sum(
            len(step.candidate_mask) for episode in finished.values() for step in episode.steps if isinstance(step, RolloutStep)
        )
        profile.gnn_cache_hits, profile.gnn_cache_misses = cache.hits - cache_hits, cache.misses - cache_misses
        return RolloutBatch(policies.versions, tuple(finished[i] for i in range(len(finished))))


@dataclass(frozen=True)
class PPOBatch:
    versions: PolicyVersions
    steps: tuple[RolloutStep, ...]
    inputs: EntityBatch
    actions: Tensor
    old_log_prob: Tensor
    old_value: Tensor

    def evaluate(self, model: PolicyModel, *, bf16: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Recompute log probability of the recorded action, value and entropy with gradients."""
        with network_precision(self.actions.device, bf16):
            logits, value = model.score(self.inputs)
        dist = Categorical(logits=logits.float())
        return dist.log_prob(self.actions), value.float(), dist.entropy()


def collate_ppo(batches: Sequence[RolloutBatch], model: PolicyModel) -> PPOBatch:
    """Keep behavior-policy cohorts separate; preserve episode and decision order."""
    if not batches or any(batch.versions != batches[0].versions for batch in batches):
        raise ValueError("PPO 组批需要相同的采样版本")
    versions = batches[0].versions
    role = model_role(model)
    steps = tuple(step for batch in batches for episode in batch.episodes for step in episode.for_model(role))
    return collate_ppo_steps(steps, model, versions)


def collate_ppo_steps(steps: tuple[RolloutStep, ...], model: PolicyModel, versions: PolicyVersions,
                      *, inputs: EntityBatch | None = None) -> PPOBatch:
    """Collate only one model's minibatch, retaining original action indices."""
    role = model_role(model)
    if not steps or any(step.model != role or step.policy_version != versions[role] for step in steps):
        raise ValueError(f"PPO 组批缺少一致的 {role} 采样记录")

    device = next(model.parameters()).device
    if inputs is None:
        inputs = collate_entity_observations([step.observation for step in steps], device=device)
    mask = inputs.candidate_mask
    validate_recorded_actions(steps, mask)
    return PPOBatch(versions, steps, inputs,
                    torch.tensor([step.action_index for step in steps], device=device),
                    torch.tensor([step.old_log_prob for step in steps], device=device, dtype=torch.float32),
                    torch.tensor([step.old_value for step in steps], device=device, dtype=torch.float32))


def validate_recorded_actions(steps: Sequence[RolloutStep], mask: Tensor) -> None:
    for step, row in zip(steps, mask.tolist()):
        count = step.observation.num_actions
        if bytes(row[:count]) != bytes(step.candidate_mask) or not (
            0 <= step.action_index < count and row[step.action_index]
        ):
            raise ValueError("候选掩码与采样记录不一致")

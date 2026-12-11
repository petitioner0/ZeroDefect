"""Three PPO learners on complete, terminal-rewarded game groups."""
from __future__ import annotations

import tomllib
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .combat_sil import CombatReplayBuffer, CombatSILConfig, CombatSILStats, SILUpdateStats, update_combat_sil
from .decision_router import ModelRole, route_decision
from .entity_models import CombatModel, ResourceModel
from .group_rollout import GroupRollout, GroupRolloutCollector
from .map_policy import MapPolicyModel
from .ppo import clipped_policy_loss, gae
from .routed_rollout import EpisodeTrajectory, PolicyModel, PolicyVersions, RolloutPolicies, RolloutStep, StepType, collate_ppo_steps


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 1.0
    gae_lambda: float = 0.99
    learning_rate: float = 3e-4
    clip: float = 0.2
    epochs: int = 2
    value_loss_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    target_kl: float | None = 0.02
    minibatch_size: int = 128
    max_grad_norm: float = 1.0
    adam_eps: float = 1e-5


@dataclass(frozen=True)
class RoutedPPOConfig:
    combat: PPOConfig = PPOConfig()
    resource: PPOConfig = PPOConfig()
    map: PPOConfig = PPOConfig(learning_rate=1e-4, minibatch_size=8)
    sil: CombatSILConfig = CombatSILConfig()
    gamma_plan: float = 1.0
    lambda_plan: float = 1.0
    virtual_policy_loss_weight: float = 1.0
    virtual_value_loss_weight: float = 1.0
    environment_policy_loss_weight: float = 1.0
    environment_value_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.gamma_plan != 1.0 or not 0 <= self.lambda_plan <= 1:
            raise ValueError("gamma_plan 必须为 1，lambda_plan 必须在 0–1 之间")
        weights = (self.virtual_policy_loss_weight, self.virtual_value_loss_weight,
                   self.environment_policy_loss_weight, self.environment_value_loss_weight)
        if any(not np.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("PPO 步类型损失权重必须为有限非负数")
        if any(not (0 <= self[role].gamma <= 1 and 0 <= self[role].gae_lambda <= 1) for role in ModelRole):
            raise ValueError("环境折扣和 GAE lambda 必须在 0–1 之间")

    def __getitem__(self, role: ModelRole) -> PPOConfig:
        return getattr(self, role.value)

    @classmethod
    def from_toml(cls, path: Path) -> RoutedPPOConfig:
        with path.open("rb") as file:
            return cls.from_dict(tomllib.load(file))

    @classmethod
    def from_dict(cls, raw: dict) -> RoutedPPOConfig:
        config = cls()
        sections = {"defaults", "sil", *(role.value for role in ModelRole)}
        step_fields = config.__dataclass_fields__.keys() - sections
        unexpected = raw.keys() - sections - step_fields
        if unexpected:
            raise ValueError(f"未知 PPO 配置段 {sorted(unexpected)}")
        def environment_settings(settings: dict) -> dict:
            aliases = {"gamma_env": "gamma", "lambda_env": "gae_lambda"}
            return {aliases.get(key, key): value for key, value in settings.items()}

        defaults = environment_settings(raw.get("defaults", {}))
        models = {role.value: PPOConfig(**(asdict(config[role]) | defaults |
                                         environment_settings(raw.get(role.value, {})))) for role in ModelRole}
        return cls(**models, sil=CombatSILConfig(**raw.get("sil", {})), **{key: raw[key] for key in raw.keys() & step_fields})


@dataclass(frozen=True)
class DecisionGAE:
    steps: tuple[RolloutStep, ...]
    rewards: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


def _chain_gae(steps: tuple[RolloutStep, ...], indices: list[int], end: int, boot: float) -> DecisionGAE:
    chain = tuple(steps[i] for i in indices)
    rewards = np.empty(len(chain), dtype=np.float32)
    discounts = np.empty_like(rewards)
    for i, (start, stop) in enumerate(zip(indices, (*indices[1:], end), strict=True)):
        reward, discount = 0.0, 1.0
        # Keep the original discount clock across all transitions in this interval.
        for step in steps[start:stop]:
            reward += discount * step.reward
            discount *= 0.0 if step.terminated else step.gamma
        rewards[i], discounts[i] = reward, discount

    values = np.array([step.old_value for step in chain], dtype=np.float32)
    lambdas = np.array([step.gae_lambda for step in chain], dtype=np.float32)
    advantages, returns = gae(values, rewards, discounts, lambdas, boot=boot)
    return DecisionGAE(chain, rewards, advantages, returns)


def decision_gae(episode: EpisodeTrajectory) -> dict[ModelRole, list[DecisionGAE]]:
    """Build one chain per battle and one per episode for each of Resource and Map."""
    steps = episode.steps
    cutoff_role = None
    if episode.termination == "game_over" and steps and steps[-1].terminated:
        boot = 0.0
    elif (episode.termination == "step_limit" and episode.bootstrap_value is not None
          and episode.final_observation is not None):
        boot = episode.bootstrap_value
        cutoff_role = episode.bootstrap_role or route_decision(episode.final_observation)
    else:
        raise ValueError(f"轨迹 {episode.episode_id} 缺少真实终局或截断自举价值")

    targets: dict[ModelRole, list[DecisionGAE]] = {role: [] for role in ModelRole}
    pending: dict[ModelRole, list[int]] = {role: [] for role in ModelRole}
    combat = ModelRole.COMBAT
    for index, step in enumerate(steps):
        pending[step.model].append(index)
        if step.battle_ended and pending[combat]:
            end = index + 1
            exit_value = steps[end].old_value if end < len(steps) else boot
            targets[combat].append(_chain_gae(steps, pending[combat], end, exit_value))
            pending[combat].clear()

    for role, indices in pending.items():
        end, end_value = len(steps), boot
        if indices and episode.termination == "step_limit" and role != cutoff_role:
            # Use the last observed decision of this role as the endpoint.
            end = indices.pop()
            end_value = steps[end].old_value
        if indices:
            targets[role].append(_chain_gae(steps, indices, end, end_value))
    return targets


@dataclass(frozen=True)
class StepPPOStats:
    samples: int
    actor_samples: int
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    advantage_mean: float
    advantage_std: float
    advantage_quantiles: tuple[float, ...]


@dataclass(frozen=True)
class PPOStats:
    samples: int
    updates: int = 0
    epochs_completed: int = 0
    early_stopped: bool = False
    policy_loss: float | None = None
    value_loss: float | None = None
    entropy: float | None = None
    approx_kl: float | None = None
    clip_fraction: float | None = None
    gradient_norm: float | None = None
    effective_samples: int = 0
    value_explained_variance: float | None = None
    virtual: StepPPOStats | None = None
    environment: StepPPOStats | None = None


@dataclass(frozen=True)
class TrainingIteration:
    groups: tuple[GroupRollout, ...]
    versions: PolicyVersions
    stats: dict[ModelRole, PPOStats]
    sil: CombatSILStats | None = None

    @property
    def win_rate(self) -> float:
        results = [episode.terminal_reward.result for group in self.groups for episode in group.batch.episodes]
        return sum(result.win for result in results) / len(results)


class RoutedPPOTrainer:
    """Optimize each model independently and publish the next cohort together."""

    def __init__(self, combat: CombatModel, resource: ResourceModel, map_model: MapPolicyModel, *,
                 config: RoutedPPOConfig = RoutedPPOConfig(), versions: PolicyVersions = PolicyVersions(0, 0, 0),
                 seed: int | None = None, rollout_device: torch.device | str | None = None,
                 map_rollout_device: torch.device | str | None = None, map_cuda_graphs: bool = False,
                 bf16: bool = False, frozen_roles: frozenset[ModelRole] = frozenset()) -> None:
        self.config = config
        self._rollout_device = rollout_device
        self._map_rollout_device = map_rollout_device
        self._map_cuda_graphs = map_cuda_graphs
        self.bf16 = bf16
        self.frozen_roles = frozen_roles
        self._models = {ModelRole.COMBAT: combat, ModelRole.RESOURCE: resource, ModelRole.MAP: map_model}
        for role in ModelRole:
            cfg = config[role]
            if cfg.minibatch_size < 1 or cfg.epochs < 1:
                raise ValueError(f"{role} 的 minibatch_size 和 epochs 必须为正数")
        self._optimizers = {role: torch.optim.Adam(model.parameters(), lr=config[role].learning_rate,
                                                    eps=config[role].adam_eps) for role, model in self._models.items()}
        seeds = np.random.SeedSequence(seed).spawn(4)
        self._rngs = {role: np.random.default_rng(child) for role, child in zip(ModelRole, seeds)}
        self._sil_rng = np.random.default_rng(seeds[-1])
        self._combat_replay = CombatReplayBuffer(config.sil)
        self._completed_iterations = 0
        self._environment_interactions = 0
        self._optimizer_steps = {role: 0 for role in ModelRole}
        self._sil_credit = 0.0
        self.sil_stats: CombatSILStats | None = None
        self._policies = self._capture(versions)

    @property
    def policies(self) -> RolloutPolicies:
        return self._policies

    @property
    def training_step(self) -> int:
        return self._completed_iterations

    @property
    def environment_interactions(self) -> int:
        return self._environment_interactions

    def learning_rate(self, role: ModelRole) -> float:
        return float(self._optimizers[role].param_groups[0]["lr"])

    def set_learning_rate(self, role: ModelRole, rate: float) -> None:
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("学习率必须为有限正数")
        for group in self._optimizers[role].param_groups:
            group["lr"] = rate

    def _capture(self, versions: PolicyVersions) -> RolloutPolicies:
        return RolloutPolicies(self._models[ModelRole.COMBAT], self._models[ModelRole.RESOURCE],
                               self._models[ModelRole.MAP], versions, device=self._rollout_device,
                               map_device=self._map_rollout_device, map_cuda_graphs=self._map_cuda_graphs,
                               environment_discounts={role: (self.config[role].gamma, self.config[role].gae_lambda)
                                                      for role in ModelRole},
                               lambda_plan=self.config.lambda_plan)

    def run_iteration(self, collector: GroupRolloutCollector, game_seeds: Sequence[str], *,
                      character: str, ascension: int, policy_seed: int | None = None,
                      observed_win_rate: float | None = None) -> TrainingIteration:
        if not game_seeds:
            raise ValueError("每轮训练至少需要一个完整 Group")
        groups = collector.collect_many(self.policies, character=character, ascension=ascension, game_seeds=game_seeds,
                                        policy_seed=policy_seed, observed_win_rate=observed_win_rate)
        stats = self.update(groups)
        return TrainingIteration(groups, self.policies.versions, stats, self.sil_stats)

    def update(self, groups: Sequence[GroupRollout]) -> dict[ModelRole, PPOStats]:
        published = self.policies
        versions = published.versions
        episodes = []
        if not groups:
            raise ValueError("PPO 更新需要完整的 Group")
        for group in groups:
            batch = group.batch
            if batch.versions != versions:
                raise ValueError("PPO 更新需要当前发布的三模型采样版本")
            if len(batch.episodes) < 2:
                raise ValueError("PPO 更新需要完整的 Group")
            for episode in batch.episodes:
                reward = episode.terminal_reward
                if reward is None or reward.policy_versions != versions or len(reward.group_results) != len(batch.episodes):
                    raise ValueError(f"轨迹 {episode.episode_id} 缺少当前版本的组内终局奖励")
                if any(step.policy_version != versions[step.model] for step in episode.steps):
                    raise ValueError(f"轨迹 {episode.episode_id} 混入其他策略版本")
                episodes.append(episode)

        trajectories: dict[ModelRole, list[DecisionGAE]] = {role: [] for role in ModelRole}
        for episode in episodes:
            for role, chains in decision_gae(episode).items():
                trajectories[role].extend(chains)
        iteration = self._completed_iterations + 1
        combat = ModelRole.COMBAT
        combat_frozen = combat in self.frozen_roles
        historical = () if combat_frozen else self._combat_replay.historical(iteration)
        expired = 0 if combat_frozen else len(self._combat_replay) - len(historical)
        historic_floors = {sample.step.episode_id: sample.terminal_reward.result.final_floor for sample in historical}
        current_floors = Counter(episode.terminal_reward.result.final_floor for episode in episodes)
        previous_floors = self.sil_stats.current_final_floors if self.sil_stats is not None else {}
        sil_config = self.config.sil
        next_interactions = self._environment_interactions + sum(
            step.step_type == StepType.ENVIRONMENT for episode in episodes for step in episode.steps
        )
        reset_at = None
        if sil_config.enabled and not combat_frozen and sil_config.reset_interval_steps:
            threshold = next_interactions // sil_config.reset_interval_steps * sil_config.reset_interval_steps
            if self._environment_interactions < threshold:
                reset_at = threshold
        stats = {}
        optimizer_states = {}
        try:
            for role, chains in trajectories.items():
                if not chains or role in self.frozen_roles:
                    stats[role] = PPOStats(samples=0)
                    continue
                steps = tuple(step for chain in chains for step in chain.steps)
                advantages = np.concatenate([chain.advantages for chain in chains])
                returns = np.concatenate([chain.returns for chain in chains])
                optimizer_states[role] = deepcopy(self._optimizers[role].state_dict())
                stats[role] = self._update_model(role, steps, advantages, returns, versions)
            replay_stats = SILUpdateStats()
            if not combat_frozen:
                budget = self._sil_credit + stats[combat].updates * sil_config.replay_update_ratio if sil_config.enabled else 0.0
                batches = int(budget)
                replay_stats = update_combat_sil(self._models[combat], self._optimizers[combat], historical, sil_config,
                                                 batches=batches, iteration=iteration, rng=self._sil_rng,
                                                 max_grad_norm=self.config.combat.max_grad_norm, bf16=self.bf16)
            next_versions = PolicyVersions(**{role.value: versions[role] + int(stats[role].updates > 0)
                                               for role in ModelRole})
            next_policies = self._capture(next_versions) if next_versions != versions else published
            if reset_at is not None:
                self._combat_replay.clear()
            elif sil_config.enabled and not combat_frozen:
                self._combat_replay.record(episodes, iteration=iteration)
        except Exception:
            for role, optimizer_state in optimizer_states.items():
                self._models[role].load_state_dict(published._models[role].state_dict())
                self._optimizers[role].load_state_dict(optimizer_state)
                self._optimizers[role].zero_grad(set_to_none=True)
            raise
        self._policies = next_policies
        self._completed_iterations = iteration
        self._environment_interactions = next_interactions
        for role in ModelRole:
            self._optimizer_steps[role] += stats[role].updates
        self._optimizer_steps[combat] += replay_stats.updates
        if not combat_frozen:
            self._sil_credit = 0.0 if reset_at is not None else budget - batches
        self.sil_stats = CombatSILStats(
            replay=replay_stats, buffer_size=len(self._combat_replay), expired_samples=expired,
            historical_ages=dict(Counter(sample.age_at(iteration) for sample in historical)),
            historical_final_floors=dict(Counter(historic_floors.values())), previous_final_floors=previous_floors,
            current_final_floors=dict(current_floors),
            buffer_observation_bytes_estimate=self._combat_replay.observation_bytes_estimate,
            reset_at_training_steps=reset_at,
        )
        return stats

    @torch.enable_grad()
    def _update_model(self, role: ModelRole, steps: tuple[RolloutStep, ...], advantages: np.ndarray,
                      returns: np.ndarray, versions: PolicyVersions) -> PPOStats:
        cfg = self.config[role]
        # Match the behavior distribution even when the model config has dropout.
        model: PolicyModel = self._models[role].eval()
        optimizer = self._optimizers[role]
        virtual = np.array([step.step_type == StepType.VIRTUAL for step in steps])
        active_actor = (np.array([sum(step.candidate_mask) > 1 for step in steps])
                        if role == ModelRole.MAP else np.ones(len(steps), dtype=bool))
        by_type = (virtual, ~virtual)
        value_counts = np.array([group.sum() for group in by_type])
        actor_counts = np.array([(group & active_actor).sum() for group in by_type])
        policy_weights = (self.config.virtual_policy_loss_weight, self.config.environment_policy_loss_weight)
        value_weights = (self.config.virtual_value_loss_weight, self.config.environment_value_loss_weight)
        normalized = np.zeros_like(advantages)
        for group in by_type:
            rows = group & active_actor
            if rows.any():
                selected = advantages[rows]
                normalized[rows] = (selected - selected.mean()) / (selected.std() + 1e-8)
        old_values = np.fromiter((step.old_value for step in steps), dtype=np.float64, count=len(steps))
        target_variance = float(np.var(returns.astype(np.float64)))
        explained = 1 - float(np.var(returns - old_values)) / target_variance if target_variance > 0 else None
        effective = np.zeros(len(steps), dtype=bool)
        sums = np.zeros((2, 5))
        measured = np.zeros((2, 5), dtype=np.int64)
        grad_sum = 0.0
        updates = epochs = 0
        stopped = False
        for _ in range(cfg.epochs):
            order = self._rngs[role].permutation(len(steps))
            for start in range(0, len(steps), cfg.minibatch_size):
                indices = order[start:start + cfg.minibatch_size]
                batch = collate_ppo_steps(tuple(steps[i] for i in indices), model, versions)
                log_prob, value, entropy = batch.evaluate(model, bf16=self.bf16)
                advantages_mb = torch.as_tensor(normalized[indices], device=value.device)
                returns_mb = torch.as_tensor(returns[indices], device=value.device)
                log_ratio = log_prob.float() - batch.old_log_prob
                ratio = log_ratio.exp()
                loss = value.new_zeros(())
                scale = len(steps) / len(indices)
                for kind, group in enumerate(by_type):
                    in_group = group[indices]
                    if not in_group.any():
                        continue
                    rows = torch.as_tensor(np.flatnonzero(in_group), device=value.device)
                    value_loss = F.mse_loss(value[rows].float(), returns_mb[rows])
                    # Normalize by the cohort frequency, so each step type has its configured
                    # influence across an epoch even if a minibatch contains only one type.
                    value_weight = cfg.value_loss_coefficient * value_weights[kind]
                    if value_weight:
                        loss = loss + (value_weight * len(rows) * scale / value_counts[kind]) * value_loss
                    actor_rows = torch.as_tensor(np.flatnonzero(in_group & active_actor[indices]), device=value.device)
                    policy_loss, entropy_mean, kl, clip_frac = (value.new_zeros(()),) * 4
                    if len(actor_rows):
                        actor_ratio = ratio[actor_rows]
                        policy_loss = clipped_policy_loss(actor_ratio, advantages_mb[actor_rows], cfg.clip)
                        entropy_mean = entropy[actor_rows].mean()
                        log_change = log_ratio[actor_rows].detach()
                        kl = (torch.expm1(log_change) - log_change).mean()
                        clip_frac = ((actor_ratio.detach() - 1).abs() > cfg.clip).float().mean()
                        if policy_weights[kind]:
                            loss = loss + (policy_weights[kind] * len(actor_rows) * scale / actor_counts[kind]) * (
                                policy_loss - cfg.entropy_coefficient * entropy_mean
                            )
                    measures = torch.stack((policy_loss.detach(), value_loss.detach(), entropy_mean.detach(),
                                            kl, clip_frac)).tolist()
                    if not np.isfinite(measures).all():
                        raise FloatingPointError(f"{role} PPO 统计出现非有限值")
                    counts = np.array([len(actor_rows), len(rows), len(actor_rows), len(actor_rows), len(actor_rows)])
                    sums[kind] += counts * measures
                    measured[kind] += counts
                    stopped |= cfg.target_kl is not None and policy_weights[kind] > 0 and measures[3] > cfg.target_kl
                if stopped:
                    break
                if not loss.requires_grad:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                effective[indices] = True
                grad_sum += norm.item()
                updates += 1
            if stopped:
                break
            epochs += 1
        policy_loss, value_loss, entropy, approx_kl, clip_fraction = (
            sums.sum(axis=0) / measured.sum(axis=0).clip(min=1)
        ).tolist()
        breakdown = []
        for kind, group in enumerate(by_type):
            raw = advantages[group]
            policy, critic, action_entropy, kl, _ = (sums[kind] / measured[kind].clip(min=1)).tolist()
            breakdown.append(StepPPOStats(
                len(raw), int(actor_counts[kind]), policy, critic, action_entropy, kl,
                float(raw.mean()), float(raw.std()), tuple(np.quantile(raw, [0, 0.05, 0.5, 0.95, 1]).tolist()),
            ) if len(raw) else None)
        return PPOStats(samples=len(steps), updates=updates, epochs_completed=epochs, early_stopped=stopped,
                        policy_loss=policy_loss, value_loss=value_loss, entropy=entropy, approx_kl=approx_kl,
                        clip_fraction=clip_fraction, gradient_norm=grad_sum / updates if updates else None,
                        effective_samples=int(effective.sum()), value_explained_variance=explained,
                        virtual=breakdown[0], environment=breakdown[1])

    def state_dict(self) -> dict:
        return {"versions": asdict(self.policies.versions), "ppo_config": asdict(self.config),
                "frozen_roles": sorted(role.value for role in self.frozen_roles),
                "models": {role.value: model.state_dict() for role, model in self._models.items()},
                "model_configs": {role.value: asdict(model.config) for role, model in self._models.items()},
                "optimizers": {role.value: optimizer.state_dict() for role, optimizer in self._optimizers.items()},
                "training_step": self.training_step, "environment_interactions": self.environment_interactions,
                "optimizer_steps": {role.value: count for role, count in self._optimizer_steps.items()},
                "rng": {role.value: rng.bit_generator.state for role, rng in self._rngs.items()},
                "sil_rng": self._sil_rng.bit_generator.state, "sil_credit": self._sil_credit,
                "sil_stats": asdict(self.sil_stats) if self.sil_stats is not None else None,
                "sil_replay": self._combat_replay.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if RoutedPPOConfig.from_dict(state["ppo_config"]) != self.config:
            raise ValueError("检查点的 PPO/SIL 配置与训练器不一致")
        self.frozen_roles = frozenset(ModelRole(role) for role in state.get("frozen_roles", ()))
        for role, model in self._models.items():
            saved_config = state["model_configs"][role.value]
            if role == ModelRole.MAP:
                saved_config = {"extended_observation": False} | saved_config
            if saved_config != asdict(model.config):
                raise ValueError(f"{role} 检查点的模型配置不一致")
            model.load_state_dict(state["models"][role.value])
            optimizer = self._optimizers[role]
            optimizer.load_state_dict(state["optimizers"][role.value])
            if isinstance(model, MapPolicyModel):
                encoder = model.state_encoder
                moments = optimizer.state.get(encoder.projections["state"].weight, {})
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in moments:
                        moments[name] = encoder.expand_preplan_column(moments[name])
            self._rngs[role].bit_generator.state = state["rng"][role.value]
            self._optimizer_steps[role] = state["optimizer_steps"][role.value]
        self._completed_iterations = state["training_step"]
        self._environment_interactions = state["environment_interactions"]
        self._sil_rng.bit_generator.state = state["sil_rng"]
        self._sil_credit = state["sil_credit"]
        self._combat_replay.load_state_dict(state["sil_replay"])
        saved_stats = state["sil_stats"]
        self.sil_stats = (CombatSILStats(**(saved_stats | {"replay": SILUpdateStats(**saved_stats["replay"])}))
                          if saved_stats is not None else None)
        self._policies = self._capture(PolicyVersions(**state["versions"]))

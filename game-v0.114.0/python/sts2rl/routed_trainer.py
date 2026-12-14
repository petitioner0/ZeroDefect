"""Combat/Resource PPO and a supervised Map learner on complete, terminal-rewarded game groups."""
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
from .map_training import MapSample, MapStats, MapTrainingConfig, adopted_samples, train_map
from .ppo import clipped_policy_loss, gae
from .ppo_inputs import PPOInputCache
from .routed_rollout import EpisodeTrajectory, PolicyModel, PolicyVersions, RolloutPolicies, RolloutStep, MapMove, collate_ppo_steps

PPO_ROLES = (ModelRole.COMBAT, ModelRole.RESOURCE)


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
    sil: CombatSILConfig = CombatSILConfig()
    environment_policy_loss_weight: float = 1.0
    environment_value_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        weights = (self.environment_policy_loss_weight, self.environment_value_loss_weight)
        if any(not np.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("PPO 步类型损失权重必须为有限非负数")
        if any(not (0 <= self[role].gamma <= 1 and 0 <= self[role].gae_lambda <= 1) for role in PPO_ROLES):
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
        sections = {"defaults", "sil", *(role.value for role in PPO_ROLES)}
        step_fields = config.__dataclass_fields__.keys() - sections
        unexpected = raw.keys() - sections - step_fields
        if unexpected:
            raise ValueError(f"未知 PPO 配置段 {sorted(unexpected)}")
        def environment_settings(settings: dict) -> dict:
            aliases = {"gamma_env": "gamma", "lambda_env": "gae_lambda"}
            return {aliases.get(key, key): value for key, value in settings.items()}

        defaults = environment_settings(raw.get("defaults", {}))
        models = {role.value: PPOConfig(**(asdict(config[role]) | defaults |
                                         environment_settings(raw.get(role.value, {})))) for role in PPO_ROLES}
        return cls(**models, sil=CombatSILConfig(**raw.get("sil", {})), **{key: raw[key] for key in raw.keys() & step_fields})


@dataclass(frozen=True)
class DecisionGAE:
    steps: tuple[RolloutStep, ...]
    rewards: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


def _chain_gae(steps: tuple[RolloutStep | MapMove, ...], indices: list[int], end: int, boot: float) -> DecisionGAE:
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
    """Build one chain per battle and one per episode for Resource."""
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

    targets: dict[ModelRole, list[DecisionGAE]] = {role: [] for role in PPO_ROLES}
    pending: dict[ModelRole, list[int]] = {role: [] for role in PPO_ROLES}
    combat = ModelRole.COMBAT
    for index, step in enumerate(steps):
        if step.model == ModelRole.MAP:
            continue
        pending[step.model].append(index)
        if step.battle_ended and pending[combat]:
            end = index + 1
            # A map move has no PPO value. Fold it into the exit interval
            # and bootstrap at the next real actor, never a path probability.
            while end < len(steps) and steps[end].model == ModelRole.MAP:
                end += 1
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
    environment: StepPPOStats | None = None


@dataclass(frozen=True)
class TrainingIteration:
    groups: tuple[GroupRollout, ...]
    versions: PolicyVersions
    stats: dict[ModelRole, PPOStats | MapStats]
    sil: CombatSILStats | None = None

    @property
    def win_rate(self) -> float:
        results = [episode.terminal_reward.result for group in self.groups for episode in group.batch.episodes]
        return sum(result.win for result in results) / len(results)


class RoutedPPOTrainer:
    """Optimize each model independently and publish the next cohort together."""

    def __init__(self, combat: CombatModel, resource: ResourceModel, map_model: MapPolicyModel, *,
                 config: RoutedPPOConfig = RoutedPPOConfig(), versions: PolicyVersions = PolicyVersions(0, 0, 0),
                 map_training: MapTrainingConfig = MapTrainingConfig(),
                 seed: int | None = None, rollout_device: torch.device | str | None = None,
                 map_rollout_device: torch.device | str | None = None, map_cuda_graphs: bool = False,
                 bf16: bool = False, frozen_roles: frozenset[ModelRole] = frozenset()) -> None:
        self.config = config
        self._rollout_device = rollout_device
        self._map_rollout_device = map_rollout_device
        self._map_cuda_graphs = map_cuda_graphs
        self.bf16 = bf16
        self.map_training = map_training
        self.map_samples = 0
        self.frozen_roles = frozen_roles | (frozenset({ModelRole.MAP}) if map_training.frozen else frozenset())
        self._models = {ModelRole.COMBAT: combat, ModelRole.RESOURCE: resource, ModelRole.MAP: map_model}
        for role in PPO_ROLES:
            cfg = config[role]
            if cfg.minibatch_size < 1 or cfg.epochs < 1:
                raise ValueError(f"{role} 的 minibatch_size 和 epochs 必须为正数")
        self._optimizers = {role: torch.optim.Adam(model.parameters(), lr=config[role].learning_rate,
                                                    eps=config[role].adam_eps) for role, model in self._models.items() if role in PPO_ROLES}
        self._optimizers[ModelRole.MAP] = torch.optim.Adam(map_model.parameters(), lr=map_training.learning_rate)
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

    def _capture(self, versions: PolicyVersions, previous: RolloutPolicies | None = None) -> RolloutPolicies:
        return RolloutPolicies(self._models[ModelRole.COMBAT], self._models[ModelRole.RESOURCE],
                               self._models[ModelRole.MAP], versions, device=self._rollout_device,
                               map_device=self._map_rollout_device, map_cuda_graphs=self._map_cuda_graphs, previous=previous,
                               environment_discounts={role: (self.config[role].gamma, self.config[role].gae_lambda)
                                                      for role in PPO_ROLES} |
                                                     {ModelRole.MAP: (self.map_training.move_discount, 0.)})

    def run_iteration(self, collector: GroupRolloutCollector, game_seeds: Sequence[str], *,
                      character: str, ascension: int, policy_seed: int | None = None,
                      observed_win_rate: float | None = None) -> TrainingIteration:
        if not game_seeds:
            raise ValueError("每轮训练至少需要一个完整 Group")
        groups = collector.collect_many(self.policies, character=character, ascension=ascension, game_seeds=game_seeds,
                                        policy_seed=policy_seed, observed_win_rate=observed_win_rate)
        stats = self.update(groups)
        return TrainingIteration(groups, self.policies.versions, stats, self.sil_stats)

    def train_map_offline(self, rows: Sequence[MapSample], versions: PolicyVersions, *, curve=None) -> MapStats:
        """Publish Map once. Do not advance the PPO, SIL, schedule or environment clocks."""
        role = ModelRole.MAP
        published = self.policies
        if role in self.frozen_roles or versions != published.versions or not rows:
            raise ValueError("离线训练需要可更新的 Map 和当前冻结快照采集的有效轨迹")
        optimizer, rng = self._optimizers[role], self._rngs[role]
        before = deepcopy(optimizer.state_dict())
        rng_state = deepcopy(rng.bit_generator.state)
        try:
            stats = train_map(self._models[role], optimizer, rng, rows, self.map_training,
                              bf16=self.bf16, epochs=self.map_training.offline_epochs, curve=curve)
            next_versions = PolicyVersions(versions.combat, versions.resource, versions.map + 1)
            policies = self._capture(next_versions, published)
        except Exception:
            rng.bit_generator.state = rng_state
            self._models[role].load_state_dict(published._models[role].state_dict())
            optimizer.load_state_dict(before)
            optimizer.zero_grad(set_to_none=True)
            raise
        self._policies = policies
        self._optimizer_steps[role] += stats.updates
        self.map_samples += stats.samples
        return stats

    def update(self, groups: Sequence[GroupRollout]) -> dict[ModelRole, PPOStats | MapStats]:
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
                if (any(step.policy_version != versions[step.model] for step in episode.steps)
                        or any(plan.version != versions.map for plan in episode.map_plans)):
                    raise ValueError(f"轨迹 {episode.episode_id} 混入其他策略版本")
                episodes.append(episode)

        trajectories: dict[ModelRole, list[DecisionGAE]] = {role: [] for role in PPO_ROLES}
        if any(role not in self.frozen_roles for role in PPO_ROLES):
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
        next_interactions = self._environment_interactions + sum(len(e.steps) for e in episodes)
        reset_at = None
        if sil_config.enabled and not combat_frozen and sil_config.reset_interval_steps:
            threshold = next_interactions // sil_config.reset_interval_steps * sil_config.reset_interval_steps
            if self._environment_interactions < threshold:
                reset_at = threshold
        stats = {}
        optimizer_states = {}
        map_role = ModelRole.MAP
        rng_states = [deepcopy(rng.bit_generator.state) for rng in (*self._rngs.values(), self._sil_rng)]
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
                if batches and historical and combat not in optimizer_states:
                    optimizer_states[combat] = deepcopy(self._optimizers[combat].state_dict())
                replay_stats = update_combat_sil(self._models[combat], self._optimizers[combat], historical, sil_config,
                                                 batches=batches, iteration=iteration, rng=self._sil_rng,
                                                 max_grad_norm=self.config.combat.max_grad_norm, bf16=self.bf16)
            rows = [] if map_role in self.frozen_roles else [row for ep in episodes for row in adopted_samples(ep)]
            if rows:
                optimizer_states[map_role] = deepcopy(self._optimizers[map_role].state_dict())
            stats[map_role] = train_map(self._models[map_role], self._optimizers[map_role], self._rngs[map_role],
                                        rows, self.map_training, bf16=self.bf16)
            next_versions = PolicyVersions(**{role.value: versions[role] + int(stats[role].updates > 0)
                                               for role in ModelRole})
            next_policies = self._capture(next_versions, published) if next_versions != versions else published
            if reset_at is not None:
                self._combat_replay.clear()
            elif sil_config.enabled and not combat_frozen:
                self._combat_replay.record(episodes, iteration=iteration)
        except Exception:
            for rng, prior in zip((*self._rngs.values(), self._sil_rng), rng_states, strict=True):
                rng.bit_generator.state = prior
            for role, optimizer_state in optimizer_states.items():
                self._models[role].load_state_dict(published._models[role].state_dict())
                self._optimizers[role].load_state_dict(optimizer_state)
                self._optimizers[role].zero_grad(set_to_none=True)
            raise
        self.map_samples += stats[map_role].samples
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
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        policy_weight = self.config.environment_policy_loss_weight
        value_weight = cfg.value_loss_coefficient * self.config.environment_value_loss_weight
        old_values = np.fromiter((step.old_value for step in steps), dtype=np.float64, count=len(steps))
        target_variance = float(np.var(returns.astype(np.float64)))
        explained = 1 - float(np.var(returns - old_values)) / target_variance if target_variance > 0 else None
        effective = np.zeros(len(steps), dtype=bool)
        sums = np.zeros(5)
        measured = 0
        grad_sum = 0.0
        updates = epochs = 0
        stopped = False
        # Cache only the current role's immutable inputs, for this update alone.
        device = next(model.parameters()).device
        cache = PPOInputCache([step.observation for step in steps]) if cfg.epochs > 1 else None
        for _ in range(cfg.epochs):
            order = self._rngs[role].permutation(len(steps))
            for start in range(0, len(steps), cfg.minibatch_size):
                indices = order[start:start + cfg.minibatch_size]
                inputs = cache.gather(indices, device) if cache is not None else None
                batch = collate_ppo_steps(tuple(steps[i] for i in indices), model, versions, inputs=inputs)
                log_prob, value, entropy = batch.evaluate(model, bf16=self.bf16)
                advantages_mb = torch.as_tensor(normalized[indices], device=value.device)
                returns_mb = torch.as_tensor(returns[indices], device=value.device)
                log_ratio = log_prob.float() - batch.old_log_prob
                ratio = log_ratio.exp()
                value_loss = F.mse_loss(value.float(), returns_mb)
                policy_loss = clipped_policy_loss(ratio, advantages_mb, cfg.clip)
                entropy_mean = entropy.mean()
                kl = (torch.expm1(log_ratio.detach()) - log_ratio.detach()).mean()
                clip_frac = ((ratio.detach() - 1).abs() > cfg.clip).float().mean()
                measures = torch.stack((policy_loss.detach(), value_loss.detach(), entropy_mean.detach(),
                                        kl, clip_frac)).tolist()
                if not np.isfinite(measures).all():
                    raise FloatingPointError(f"{role} PPO 统计出现非有限值")
                sums += len(indices) * np.array(measures)
                measured += len(indices)
                stopped = cfg.target_kl is not None and policy_weight > 0 and measures[3] > cfg.target_kl
                loss = value.new_zeros(())
                if value_weight:
                    loss = loss + value_weight * value_loss
                if policy_weight:
                    loss = loss + policy_weight * (policy_loss - cfg.entropy_coefficient * entropy_mean)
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
        policy_loss, value_loss, entropy, approx_kl, clip_fraction = (sums / measured).tolist()
        environment = StepPPOStats(
            len(steps), len(steps), policy_loss, value_loss, entropy, approx_kl,
            float(advantages.mean()), float(advantages.std()),
            tuple(np.quantile(advantages, [0, 0.05, 0.5, 0.95, 1]).tolist()))
        return PPOStats(samples=len(steps), updates=updates, epochs_completed=epochs, early_stopped=stopped,
                        policy_loss=policy_loss, value_loss=value_loss, entropy=entropy, approx_kl=approx_kl,
                        clip_fraction=clip_fraction, gradient_norm=grad_sum / updates if updates else None,
                        effective_samples=int(effective.sum()), value_explained_variance=explained,
                        environment=environment)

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
                "map_training": asdict(self.map_training), "map_samples": self.map_samples,
                "sil_replay": self._combat_replay.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if RoutedPPOConfig.from_dict(state["ppo_config"]) != self.config:
            raise ValueError("检查点的 PPO/SIL 配置与训练器不一致")
        if state["map_training"] != asdict(self.map_training):
            raise ValueError("Map g2 training configuration mismatch")
        self.map_samples = state["map_samples"]
        self.frozen_roles = frozenset(ModelRole(role) for role in state.get("frozen_roles", ()))
        for role, model in self._models.items():
            saved_config = state["model_configs"][role.value]
            if saved_config != asdict(model.config):
                raise ValueError(f"{role} 检查点的模型配置不一致")
            model.load_state_dict(state["models"][role.value])
            optimizer = self._optimizers[role]
            optimizer.load_state_dict(state["optimizers"][role.value])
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

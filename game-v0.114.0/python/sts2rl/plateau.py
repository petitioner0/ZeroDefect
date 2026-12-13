"""Independent plateau decisions with a shared whole-group rollout size."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, isfinite

from .decision_router import ModelRole
from .routed_trainer import PPO_ROLES, PPOStats, RoutedPPOTrainer


@dataclass(frozen=True)
class PlateauConfig:
    enabled: bool = False
    metric: str = "value_explained_variance"
    mode: str = "max"
    patience: int = 10
    min_delta: float = 0.001
    factor: float = 0.5
    min_lr: float = 1e-6
    min_effective_samples: int = 1
    rollout_growth: float = 2.0

    def __post_init__(self) -> None:
        if self.metric not in {"value_explained_variance", "value_loss", "policy_loss", "approx_kl", "entropy", "clip_fraction"}:
            raise ValueError("自动学习率调度需要一个模型自身的 PPO 指标")
        if not (self.mode in {"min", "max"} and self.patience >= 1 and self.min_delta >= 0 and
                0 < self.factor < 1 and self.min_lr > 0 and self.min_effective_samples >= 1 and
                isfinite(self.rollout_growth) and self.rollout_growth >= 1):
            raise ValueError("Plateau 学习率配置无效")


@dataclass(frozen=True)
class ScheduleConfig:
    combat: PlateauConfig = PlateauConfig()
    resource: PlateauConfig = PlateauConfig()
    pause_iterations_on_alpha_change: int = 2
    max_groups_per_iteration: int = 16
    paused: bool = False

    def __post_init__(self) -> None:
        if self.pause_iterations_on_alpha_change < 0 or self.max_groups_per_iteration < 1:
            raise ValueError("学习率暂停轮次与采样组数配置无效")

    @classmethod
    def from_dict(cls, raw: dict) -> ScheduleConfig:
        fields = dict(raw)
        defaults = fields.pop("defaults", {})
        models = {role.value: PlateauConfig(**(defaults | fields.pop(role.value, {}))) for role in PPO_ROLES}
        return cls(**fields, **models)


@dataclass
class PlateauState:
    best: float | None = None
    bad_rounds: int = 0
    reductions: int = 0


class PlateauSchedule:
    def __init__(self, config: ScheduleConfig, groups_per_iteration: int) -> None:
        self.config = config
        self.groups_per_iteration = groups_per_iteration
        self.states = {role: PlateauState() for role in PPO_ROLES}
        self.last_alpha: float | None = None
        self.pause_remaining = 0
        self.paused = config.paused

    def set_manual_rate(self, trainer: RoutedPPOTrainer, role: ModelRole, rate: float) -> None:
        trainer.set_learning_rate(role, rate)
        if role == ModelRole.MAP:
            return
        state = self.states[role]
        state.best, state.bad_rounds = None, 0

    def step(self, trainer: RoutedPPOTrainer, stats: dict[ModelRole, PPOStats], *, alpha: float) -> dict[str, float]:
        if self.last_alpha is not None and alpha != self.last_alpha:
            self.pause_remaining = self.config.pause_iterations_on_alpha_change
            for state in self.states.values():
                state.best, state.bad_rounds = None, 0
        self.last_alpha = alpha
        if self.paused or self.pause_remaining > 0:
            self.pause_remaining = max(0, self.pause_remaining - 1)
            return {}

        changes = {}
        growth = 1.0
        for role in PPO_ROLES:
            cfg = getattr(self.config, role.value)
            report = stats[role]
            value = getattr(report, cfg.metric)
            if not cfg.enabled or report.effective_samples < cfg.min_effective_samples or value is None or not isfinite(value):
                continue
            state = self.states[role]
            score = value if cfg.mode == "max" else -value
            if state.best is None or score > state.best + cfg.min_delta:
                state.best, state.bad_rounds = score, 0
                continue
            state.bad_rounds += 1
            if state.bad_rounds >= cfg.patience:
                state.bad_rounds = 0
                prior = trainer.learning_rate(role)
                rate = max(cfg.min_lr, prior * cfg.factor)
                if rate < prior:
                    trainer.set_learning_rate(role, rate)
                    state.reductions += 1
                    changes[role.value] = rate
                    growth = max(growth, cfg.rollout_growth)

        if changes and self.groups_per_iteration < self.config.max_groups_per_iteration:
            self.groups_per_iteration = min(self.config.max_groups_per_iteration, ceil(self.groups_per_iteration * growth))
        return changes

    def state_dict(self) -> dict:
        return {"states": {role.value: asdict(state) for role, state in self.states.items()},
                "groups_per_iteration": self.groups_per_iteration, "last_alpha": self.last_alpha,
                "pause_remaining": self.pause_remaining, "paused": self.paused}

    def load_state_dict(self, state: dict) -> None:
        self.states = {role: PlateauState(**state["states"][role.value]) for role in PPO_ROLES}
        self.groups_per_iteration = state["groups_per_iteration"]
        self.last_alpha = state["last_alpha"]
        self.pause_remaining = state["pause_remaining"]
        self.paused = state["paused"]

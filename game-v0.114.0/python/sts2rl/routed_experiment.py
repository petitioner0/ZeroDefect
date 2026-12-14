"""Unified experiment configuration and checkpoint files for the routed learner."""
from __future__ import annotations

import os
import random
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from sts2env.gamever import GAME_VERSION

from .entity_models import CombatModel, EntityModelConfig, ResourceModel
from .map_policy import MapPolicyConfig
from .map_training import MapTrainingConfig
from .plateau import PlateauSchedule, ScheduleConfig
from .routed_rollout import RolloutOptions
from .routed_trainer import RoutedPPOConfig, RoutedPPOTrainer
from .terminal_reward import TerminalRewardConfig


@dataclass(frozen=True)
class GameConfig:
    version: str = GAME_VERSION
    character: str = "DEFECT"
    ascension: int = 0
    mode: str = "standard"

    def __post_init__(self) -> None:
        if self.version != GAME_VERSION:
            raise ValueError(f"本仓库只支持 {GAME_VERSION}，收到 {self.version}")
        if self.mode not in ("standard", "dread"):
            raise ValueError("game.mode 必须为 standard 或 dread")


def _model_default(model: type[CombatModel] | type[ResourceModel]) -> EntityModelConfig:
    return model._read_config(Path(__file__).with_name("entity_models.toml"))


@dataclass(frozen=True)
class ModelsConfig:
    combat: EntityModelConfig = field(default_factory=lambda: _model_default(CombatModel))
    resource: EntityModelConfig = field(default_factory=lambda: _model_default(ResourceModel))
    map: MapPolicyConfig = MapPolicyConfig()

    @classmethod
    def from_dict(cls, data: dict) -> ModelsConfig:
        values = dict(data)
        shared = {}
        if "strategic_path_conditioning" in values:
            shared["strategic_path_conditioning"] = values.pop("strategic_path_conditioning")
        defaults = cls()
        combat = CombatModel._config_from_dict(asdict(defaults.combat) | shared | values.pop("combat", {}))
        resource = ResourceModel._config_from_dict(asdict(defaults.resource) | shared | values.pop("resource", {}))
        return cls(combat=combat, resource=resource, map=MapPolicyConfig(**values.pop("map", {})), **values)


@dataclass(frozen=True)
class ExperimentRolloutConfig:
    envs: int = 4
    group_size: int = 16
    groups_per_iteration: int = 4
    infer_wait_ms: float = 0.0
    max_inference_batch: int = 64
    compact_observations: bool = True
    card_reward_pick_to_skip_probability: float = 0.0
    card_reward_pick_to_skip_choices: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if min(self.envs, self.groups_per_iteration) < 1 or self.group_size < 2:
            raise ValueError("需要至少一个环境、一个训练组，每组至少两局")

    def options(self, bf16: bool) -> RolloutOptions:
        return RolloutOptions(self.infer_wait_ms, self.max_inference_batch, bf16,
                              self.card_reward_pick_to_skip_probability,
                              tuple(self.card_reward_pick_to_skip_choices))


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int | None = 0
    device: str = "cuda:0"
    threads: int = 1
    bf16: bool = False
    map_rollout_device: str | None = None
    map_cuda_graphs: bool = False

    def __post_init__(self) -> None:
        if self.threads < 1:
            raise ValueError("线程数必须为正数")


@dataclass(frozen=True)
class EvaluationConfig:
    every_iterations: int = 0
    episodes: int = 8
    seed: int = 24113
    ascension: int | None = None
    every_training_steps: int = 0
    evaluate_initial: bool = False
    reward_gate_threshold: float | None = None
    act2_clear_gate_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.every_iterations < 0 or self.every_training_steps < 0 or self.episodes < 1:
            raise ValueError("评估间隔必须非负，局数必须为正数")
        if self.ascension is not None and (type(self.ascension) is not int or not 0 <= self.ascension <= 10):
            raise ValueError("evaluation.ascension 必须为 0 到 10 的整数")
        if any(value is not None and not 0 <= value <= 1
               for value in (self.reward_gate_threshold, self.act2_clear_gate_threshold)):
            raise ValueError("评估奖励门槛的比例必须在 [0, 1] 内")


@dataclass(frozen=True)
class CheckpointConfig:
    directory: str | None = None
    latest_path: str | None = None
    backup_dir: str = "backups"
    snapshot_dir: str = "snapshots"
    best_dir: str = "."
    milestone_dir: str = "milestones"
    backup_interval_seconds: int = 30 * 60
    snapshot_interval_steps: int = 1_000_000
    best_min_win_rate_delta: float = 0.05
    act1_clear_rate: float = 0.80
    act3_reach_rate: float = 0.80

    def __post_init__(self) -> None:
        if not all(type(interval) is int and interval > 0
                   for interval in (self.backup_interval_seconds, self.snapshot_interval_steps)):
            raise ValueError("备份秒数和快照步数必须为正整数")
        if not all(0 < fraction <= 1 for fraction in
                   (self.best_min_win_rate_delta, self.act1_clear_rate, self.act3_reach_rate)):
            raise ValueError("检查点胜率提升和到达率阈值必须在 (0, 1] 内")


@dataclass(frozen=True)
class ExperimentConfig:
    game: GameConfig = GameConfig()
    models: ModelsConfig = field(default_factory=ModelsConfig)
    rollout: ExperimentRolloutConfig = ExperimentRolloutConfig()
    map_training: MapTrainingConfig = MapTrainingConfig()
    ppo: RoutedPPOConfig = RoutedPPOConfig()
    reward: TerminalRewardConfig = TerminalRewardConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()

    @classmethod
    def from_dict(cls, raw: dict) -> ExperimentConfig:
        values = dict(raw)
        ppo = dict(values.pop("ppo", {}))
        if "sil" in values:
            ppo["sil"] = ppo.get("sil", {}) | values.pop("sil")
        runtime = dict(values.pop("runtime", {}))
        runtime.pop("checkpoint_every", None)  # Legacy TOMLs and schema 2 checkpoints.
        return cls(game=GameConfig(**values.pop("game", {})), models=ModelsConfig.from_dict(values.pop("models", {})),
                   map_training=MapTrainingConfig(**values.pop("map_training", {})),
                   rollout=ExperimentRolloutConfig(**values.pop("rollout", {})), ppo=RoutedPPOConfig.from_dict(ppo),
                   reward=TerminalRewardConfig(**values.pop("reward", {})), schedule=ScheduleConfig.from_dict(values.pop("schedule", {})),
                   runtime=RuntimeConfig(**runtime), evaluation=EvaluationConfig(**values.pop("evaluation", {})),
                   checkpoint=CheckpointConfig(**values.pop("checkpoint", {})), **values)

    @classmethod
    def from_toml(cls, path: Path) -> ExperimentConfig:
        with path.open("rb") as file:
            return cls.from_dict(tomllib.load(file))


@dataclass
class ExperimentProgress:
    observed_win_rate: float | None = None
    reward_alpha: float | None = None
    evaluation_interactions: int = 0
    gpu_hours: float = 0.0
    last_backup_at: float | None = None
    best_win_rate: float | None = None
    evaluation_pending: bool = False
    last_evaluation: dict | None = None
    evaluation_step_threshold: int | None = None
    last_map_offline: dict | None = None


def save_experiment(path: Path, config: ExperimentConfig, trainer: RoutedPPOTrainer, schedule: PlateauSchedule,
                    progress: ExperimentProgress, rng: random.Random, vocabulary_hash: str) -> None:
    np_algorithm, np_words, *np_rest = np.random.get_state()
    rng_state = {"experiment": rng.getstate(), "python": random.getstate(), "torch": torch.get_rng_state(),
                 "numpy": (np_algorithm, np_words.tolist(), *np_rest),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}
    state = trainer.state_dict() | {"checkpoint_schema": 3, "experiment_config": asdict(config),
                                   "scheduler": schedule.state_dict(), "progress": asdict(progress),
                                   "reward_alpha": progress.reward_alpha, "rng_state": rng_state,
                                   "vocabulary_hash": vocabulary_hash}
    _atomic_write(path, lambda file: torch.save(state, file))


def copy_experiment(source: Path, destination: Path) -> None:
    with source.open("rb") as checkpoint:
        _atomic_write(destination, lambda file: copyfileobj(checkpoint, file))


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            temp = Path(file.name)
            write(file)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_experiment(path: Path, *, migrate_map: bool = False) -> dict:
    state = torch.load(path, weights_only=True, map_location="cpu")
    if migrate_map and state.get("checkpoint_schema") == 2:
        # Keep the actor configs, parameters, optimizer slots and random streams.
        # A new planner must not inherit the old policy's scores or pending eval.
        config = state["experiment_config"]
        config["models"]["map"] = {}
        config["schedule"].pop("map", None)
        config["map_training"] = {"move_discount": config["ppo"]["map"]["gamma"]}
        for ppo in (state["ppo_config"], config["ppo"]):
            for key in ("map", "gamma_plan", "lambda_plan", "virtual_policy_loss_weight", "virtual_value_loss_weight"):
                ppo.pop(key, None)
        return state
    if state.get("checkpoint_schema") == 3 and "map_replay" in state:
        # Early g2 checkpoints carry a compressed FIFO. Only keep its training counter.
        state["map_samples"] = state.pop("map_replay")["samples"]
        for key in ("capacity", "updates_per_interval", "update_interval"):
            state["map_training"].pop(key, None)
        settings = asdict(MapTrainingConfig(**state["map_training"]))
        state["map_training"] = settings
        state["experiment_config"]["map_training"] = dict(settings)
    if state.get("checkpoint_schema") != 3:
        raise ValueError("Map g2 requires schema 3. To import Combat/Resource use train_routed.py --reinitialize-map")
    # Upgrade both copies before the trainer checks config equality on resume.
    for models in (state["experiment_config"]["models"], state["model_configs"]):
        if models["map"].get("objective") == "current_act":
            models["map"]["objective"] = "remaining_mean"
    return state


def reset_map_state(state: dict, trainer: RoutedPPOTrainer) -> None:
    fresh = trainer.state_dict()
    for key in ("models", "model_configs", "optimizers", "optimizer_steps", "rng", "versions"):
        state[key]["map"] = fresh[key]["map"]
    for key in ("map_training", "map_samples"):
        state[key] = fresh[key]
    state["progress"].update(last_evaluation=None, evaluation_pending=False, evaluation_step_threshold=None,
                             best_win_rate=None, last_backup_at=None, last_map_offline=None)
    state["checkpoint_schema"] = 3


def restore_experiment(state: dict, trainer: RoutedPPOTrainer, schedule: PlateauSchedule, rng: random.Random,
                       vocabulary_hash: str) -> ExperimentProgress:
    if vocabulary_hash != state["vocabulary_hash"]:
        raise ValueError("检查点的内容词表与引擎不一致")
    trainer.load_state_dict(state)
    schedule.load_state_dict(state["scheduler"])
    checkpoint_rng = state["rng_state"]
    rng.setstate(checkpoint_rng["experiment"])
    random.setstate(checkpoint_rng["python"])
    torch.set_rng_state(checkpoint_rng["torch"])
    algorithm, words, *rest = checkpoint_rng["numpy"]
    np.random.set_state((algorithm, np.array(words, dtype=np.uint32), *rest))
    if torch.cuda.is_available() and checkpoint_rng["cuda"]:
        torch.cuda.set_rng_state_all(checkpoint_rng["cuda"][:torch.cuda.device_count()])
    return ExperimentProgress(**state["progress"])

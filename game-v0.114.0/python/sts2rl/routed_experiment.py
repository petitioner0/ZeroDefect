"""Unified experiment configuration and checkpoint files for the routed learner."""
from __future__ import annotations

import os
import random
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from sts2env.gamever import GAME_VERSION

from .entity_models import CombatModel, EntityModelConfig, ResourceModel
from .map_policy import MapPolicyConfig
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
        combat = EntityModelConfig(**(asdict(defaults.combat) | shared | values.pop("combat", {})))
        resource = EntityModelConfig(**(asdict(defaults.resource) | shared | values.pop("resource", {})))
        return cls(combat=combat, resource=resource, map=MapPolicyConfig(**values.pop("map", {})), **values)


@dataclass(frozen=True)
class ExperimentRolloutConfig:
    envs: int = 4
    group_size: int = 16
    groups_per_iteration: int = 1
    infer_wait_ms: float = 0.0
    max_inference_batch: int = 64
    compact_observations: bool = True

    def __post_init__(self) -> None:
        if min(self.envs, self.groups_per_iteration) < 1 or self.group_size < 2:
            raise ValueError("需要至少一个环境、一个训练组，每组至少两局")

    def options(self, bf16: bool) -> RolloutOptions:
        return RolloutOptions(self.infer_wait_ms, self.max_inference_batch, bf16)


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int | None = 0
    device: str = "cpu"
    threads: int = 1
    bf16: bool = False
    checkpoint_every: int = 1

    def __post_init__(self) -> None:
        if self.threads < 1 or self.checkpoint_every < 1:
            raise ValueError("线程数和检查点间隔必须为正数")


@dataclass(frozen=True)
class EvaluationConfig:
    every_iterations: int = 0
    episodes: int = 8
    seed: int = 24113

    def __post_init__(self) -> None:
        if self.every_iterations < 0 or self.episodes < 1:
            raise ValueError("评估间隔必须非负，局数必须为正数")


@dataclass(frozen=True)
class ExperimentConfig:
    game: GameConfig = GameConfig()
    models: ModelsConfig = field(default_factory=ModelsConfig)
    rollout: ExperimentRolloutConfig = ExperimentRolloutConfig()
    ppo: RoutedPPOConfig = RoutedPPOConfig()
    reward: TerminalRewardConfig = TerminalRewardConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    evaluation: EvaluationConfig = EvaluationConfig()

    @classmethod
    def from_dict(cls, raw: dict) -> ExperimentConfig:
        values = dict(raw)
        ppo = dict(values.pop("ppo", {}))
        if "sil" in values:
            ppo["sil"] = ppo.get("sil", {}) | values.pop("sil")
        return cls(game=GameConfig(**values.pop("game", {})), models=ModelsConfig.from_dict(values.pop("models", {})),
                   rollout=ExperimentRolloutConfig(**values.pop("rollout", {})), ppo=RoutedPPOConfig.from_dict(ppo),
                   reward=TerminalRewardConfig(**values.pop("reward", {})), schedule=ScheduleConfig.from_dict(values.pop("schedule", {})),
                   runtime=RuntimeConfig(**values.pop("runtime", {})), evaluation=EvaluationConfig(**values.pop("evaluation", {})),
                   **values)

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


def save_experiment(path: Path, config: ExperimentConfig, trainer: RoutedPPOTrainer, schedule: PlateauSchedule,
                    progress: ExperimentProgress, rng: random.Random, vocabulary_hash: str) -> None:
    np_algorithm, np_words, *np_rest = np.random.get_state()
    rng_state = {"experiment": rng.getstate(), "python": random.getstate(), "torch": torch.get_rng_state(),
                 "numpy": (np_algorithm, np_words.tolist(), *np_rest),
                 "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}
    state = trainer.state_dict() | {"checkpoint_schema": 2, "experiment_config": asdict(config),
                                   "scheduler": schedule.state_dict(), "progress": asdict(progress),
                                   "reward_alpha": progress.reward_alpha, "rng_state": rng_state,
                                   "vocabulary_hash": vocabulary_hash}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            temp = Path(file.name)
            torch.save(state, file)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_experiment(path: Path) -> dict:
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state.get("checkpoint_schema") != 2:
        raise ValueError("自回归地图训练的断点恢复需要格式 2 的三模型检查点")
    return state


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

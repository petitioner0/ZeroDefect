"""Publish resumable checkpoints at routed PPO and evaluation boundaries."""
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from time import time, time_ns

from .plateau import PlateauSchedule
from .routed_experiment import (CheckpointConfig, ExperimentConfig, ExperimentProgress, _atomic_write, copy_experiment,
                                read_experiment, save_experiment)
from .routed_trainer import RoutedPPOTrainer


def resolve_checkpoints(config: CheckpointConfig, *, directory: Path | None, output: Path | None,
                        resume: Path | None) -> CheckpointConfig:
    root = directory or config.directory
    if root is None:
        output = output or (Path(config.latest_path) if config.latest_path else resume)
        if output is None:
            raise ValueError("请配置 checkpoint.directory 或 checkpoint.latest_path，或者传入 --checkpoint-dir、--output 或 --resume")
        root = output.parent
    root = Path(root).resolve()
    latest = (output or root / (config.latest_path or "latest.pt")).resolve()
    return replace(config, directory=str(root),
                   latest_path=str(latest.relative_to(root) if latest.is_relative_to(root) else latest))


def _numbered_checkpoint(path: Path, directory: Path, prefix: str) -> bool:
    stem = path.stem.lower()
    number = stem.removeprefix(f"{prefix}-")
    return (path.parent == directory and path.suffix.lower() == ".pt" and stem != number
            and number.isascii() and number.isdigit())


def _prune(directory: Path, prefix: str, keep: int) -> None:
    files = [path for path in directory.glob(f"{prefix}-*.pt")
             if _numbered_checkpoint(path, directory, prefix) and path.is_file()]
    files.sort(key=lambda path: int(path.stem.rsplit("-", 1)[1]))
    for path in files[:-keep]:
        path.unlink(missing_ok=True)


class RoutedCheckpointStore:
    def __init__(self, config: ExperimentConfig, trainer: RoutedPPOTrainer, schedule: PlateauSchedule,
                 progress: ExperimentProgress, rng: Random, vocabulary_hash: str, *, log: Path | None = None):
        self.config, self.trainer, self.schedule = config, trainer, schedule
        self.progress, self.rng, self.vocabulary_hash = progress, rng, vocabulary_hash
        paths = config.checkpoint
        if paths.directory is None:
            raise ValueError("检查点保存目录未设置")
        root = Path(paths.directory)
        self.latest = (root / (paths.latest_path or "latest.pt")).resolve()
        self.backups = (root / paths.backup_dir).resolve()
        self.snapshots = (root / paths.snapshot_dir).resolve()
        self.evaluations = root / "evaluations"
        self.best = (root / paths.best_dir / "best.pt").resolve()
        milestone_dir = (root / paths.milestone_dir).resolve()
        self.milestones = tuple(milestone_dir / f"milestone-C{level}.pt" for level in range(8))
        log_path = log.resolve() if log else None
        for path in (self.latest, log_path):
            if path is None:
                continue
            if path in (self.best, *self.milestones) or any(
                _numbered_checkpoint(path, directory, prefix) for directory, prefix in (
                    (self.backups, "backup"), (self.snapshots, "snapshot"), (self.best.parent, "best"))
            ):
                raise ValueError(f"路径已由检查点归档使用：{path}")
        if log_path == self.latest:
            raise ValueError("日志和检查点需要不同的文件路径")
        if self.progress.last_backup_at is None:
            self.progress.last_backup_at = time()
        if self.best.is_file():
            # Resuming an older archive may predate the best checkpoint already on disk.
            best = read_experiment(self.best)["progress"].get("best_win_rate")
            if best is not None and (self.progress.best_win_rate is None or best > self.progress.best_win_rate):
                self.progress.best_win_rate = best

    def _publish(self, archives: list[Path]) -> None:
        # Serialize once. Publish archives before latest so a resumed latest includes their progress.
        first, *copies = [*archives, self.latest]
        save_experiment(first, self.config, self.trainer, self.schedule, self.progress, self.rng, self.vocabulary_hash)
        for path in copies:
            copy_experiment(first, path)

    def save_initial(self) -> None:
        if self.trainer.training_step == 0 and not self.milestones[0].exists():
            self._publish([self.milestones[0]])

    def save_iteration(self, previous_steps: int) -> None:
        paths = self.config.checkpoint
        now = time()
        steps = self.trainer.environment_interactions
        archives = []
        if now - self.progress.last_backup_at >= paths.backup_interval_seconds:
            archives.append(self.backups / f"backup-{int(now * 1_000_000_000)}.pt")
            self.progress.last_backup_at = now
        interval = paths.snapshot_interval_steps
        threshold = steps // interval * interval
        if previous_steps < threshold and not (self._snapshot_after_evaluation(threshold)
                                               and self.progress.evaluation_step_threshold == threshold):
            archives.append(self.snapshots / f"snapshot-{threshold:012d}.pt")
        self._publish(archives)
        _prune(self.backups, "backup", 3)
        _prune(self.snapshots, "snapshot", 6 if self.config.evaluation.evaluate_initial else 5)

    def _snapshot_after_evaluation(self, threshold: int) -> bool:
        spec = self.config.evaluation
        if threshold == 0:
            return spec.evaluate_initial
        gate_enabled = (spec.reward_gate_threshold is not None or spec.act2_clear_gate_threshold is not None
                        or self.config.reward.max_act2_boss_remaining_hp_ratio is not None)
        return gate_enabled and threshold % self.config.checkpoint.snapshot_interval_steps == 0

    def save_evaluation(self, evaluation: dict) -> None:
        threshold = self.progress.evaluation_step_threshold
        if threshold is not None:
            report = self.evaluations / f"evaluation-{threshold:012d}.json"
            payload = json.dumps(evaluation, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            _atomic_write(report, lambda file: file.write(payload.encode("utf-8")))
        self.progress.evaluation_pending = False
        self.progress.evaluation_step_threshold = None
        self.progress.evaluation_interactions += evaluation["interactions"]
        self.progress.last_evaluation = evaluation
        archives = []
        if threshold is not None and self._snapshot_after_evaluation(threshold):
            archives.append(self.snapshots / f"snapshot-{threshold:012d}.pt")
        rate = evaluation["win_rate"]
        if rate is not None and evaluation["complete"] == evaluation["requested"]:
            config = self.config.checkpoint
            reached = [evaluation["act1_clear_rate"] >= config.act1_clear_rate,
                       evaluation["act3_reach_rate"] >= config.act3_reach_rate]
            reached.extend(evaluation["ascension"] == 10 and rate >= threshold
                           for threshold in (0.1, 0.3, 0.5, 0.7, 0.9))
            archives.extend(path for path, passed in zip(self.milestones[1:], reached) if passed and not path.exists())
            previous = self.progress.best_win_rate
            if previous is None or (rate > previous and rate >= previous + config.best_min_win_rate_delta - 1e-12):
                self.progress.best_win_rate = rate
                archives.extend((self.best.with_name(f"best-{time_ns()}.pt"), self.best))
        self._publish(archives)
        if threshold is not None and self._snapshot_after_evaluation(threshold):
            _prune(self.snapshots, "snapshot", 6 if self.config.evaluation.evaluate_initial else 5)

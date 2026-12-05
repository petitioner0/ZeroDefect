"""Run or resume a three-policy STS2 experiment."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env import VecEnv
from sts2rl.decision_router import ModelRole
from sts2rl.entity_models import CombatModel, ResourceModel
from sts2rl.group_rollout import GroupRolloutCollector
from sts2rl.map_policy import MapPolicyModel
from sts2rl.plateau import PlateauSchedule
from sts2rl.routed_experiment import ExperimentConfig, ExperimentProgress, read_experiment, restore_experiment, save_experiment
from sts2rl.routed_rollout import RoutedRolloutCollector, policy_sampling_seeds
from sts2rl.routed_trainer import RoutedPPOConfig, RoutedPPOTrainer


def seeds(rng: Random, count: int) -> list[str]:
    return [f"{rng.getrandbits(48):012X}" for _ in range(count)]


def evaluate(config: ExperimentConfig, collector: RoutedRolloutCollector, trainer: RoutedPPOTrainer) -> dict:
    game, spec = config.game, config.evaluation
    rng = Random(spec.seed)
    requests = [{"mode": "run", "character": game.character, "ascension": game.ascension,
                 "game_mode": game.mode, "seed": seed} for seed in seeds(rng, spec.episodes)]
    policies = trainer.policies
    rollout = collector.collect(requests, policies, policy_seeds=policy_sampling_seeds(spec.episodes, rng.getrandbits(32)))
    finals = [episode.final_observation for episode in rollout.episodes
              if episode.termination == "game_over" and episode.final_observation is not None]
    return {"versions": asdict(policies.versions), "complete": len(finals), "requested": spec.episodes,
            "win_rate": sum(obs.victory for obs in finals) / len(finals) if len(finals) == spec.episodes else None,
            "floor_distribution": dict(Counter(obs.floor for obs in finals)),
            "interactions": collector.profile.interactions}


def gpu_summary(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"gpu_utilization_percent_sample": None, "gpu_peak_allocated_bytes": None}
    try:
        utilization = torch.cuda.utilization(device)
    except (ImportError, RuntimeError, OSError):
        utilization = None
    return {"gpu_utilization_percent_sample": utilization,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, required=True, help="Number of additional training rounds")
    parser.add_argument("--config", type=Path, help="Unified experiment TOML")
    parser.add_argument("--resume", type=Path, help="Resume from a routed experiment checkpoint")
    parser.add_argument("--output", type=Path, help="Output checkpoint, defaults to --resume when resuming")
    parser.add_argument("--log", type=Path, help="Append per-round metrics to a JSONL file")
    parser.add_argument("--ppo-config", type=Path, help="Legacy PPO-only TOML override for a fresh run")
    parser.add_argument("--learning-rate", action="append", default=[], metavar="ROLE=RATE")
    parser.add_argument("--pause-auto-lr", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--groups-per-iteration", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--character")
    parser.add_argument("--ascension", type=int)
    parser.add_argument("--device")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reward-alpha", type=float)
    parser.add_argument("--binary-win-rate-threshold", type=float)
    args = parser.parse_args()
    output = args.output or args.resume
    if args.iterations < 1 or output is None:
        parser.error("需要正的 --iterations，以及 --output 或 --resume")
    if args.log and args.log.resolve() == output.resolve():
        parser.error("日志和检查点需要不同的文件路径")
    if args.resume and any(x is not None for x in (args.config, args.ppo_config, args.character, args.ascension,
                                                   args.group_size, args.seed, args.reward_alpha, args.binary_win_rate_threshold)):
        parser.error("恢复时从检查点读取游戏、模型、种子、组大小和目标配置")
    if args.config and args.ppo_config:
        parser.error("使用 --config 时在同一份 TOML 内设置 PPO")

    state = read_experiment(args.resume) if args.resume else None
    config = (ExperimentConfig.from_dict(state["experiment_config"]) if state else
              ExperimentConfig.from_toml(args.config) if args.config else ExperimentConfig())
    config = replace(config,
                     game=replace(config.game, **{name: getattr(args, name) for name in ("character", "ascension")
                                                   if getattr(args, name) is not None}),
                     rollout=replace(config.rollout, **{name: getattr(args, name) for name in ("envs", "group_size", "groups_per_iteration")
                                                         if getattr(args, name) is not None}),
                     runtime=replace(config.runtime, **{name: getattr(args, name) for name in ("seed", "device", "threads")
                                                         if getattr(args, name) is not None}),
                     reward=replace(config.reward, **{name: val for name, val in (("alpha", args.reward_alpha),
                                                     ("binary_win_rate_threshold", args.binary_win_rate_threshold)) if val is not None}),
                     ppo=RoutedPPOConfig.from_toml(args.ppo_config) if args.ppo_config else config.ppo)
    device = torch.device(config.runtime.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("训练需要可用的 CPU 或 CUDA PyTorch")
    if config.runtime.bf16 and device.type == "cuda":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                parser.error("所选 CUDA 设备不支持原生 BF16，请关闭 BF16")

    rng = Random(config.runtime.seed)
    torch.set_num_threads(config.runtime.threads)
    torch.manual_seed(rng.getrandbits(32))
    schedule = PlateauSchedule(config.schedule, config.rollout.groups_per_iteration)
    progress = ExperimentProgress()
    rollout_options = config.rollout.options(config.runtime.bf16)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)

    with VecEnv(config.rollout.envs, compact=config.rollout.compact_observations) as env:
        vocab = env.envs[0].entity_vocabulary()
        vocabulary_hash = hashlib.sha256("\n".join(vocab.keys).encode("utf-8")).hexdigest()
        if any(model.vocab_size != len(vocab) for model in (config.models.combat, config.models.resource)):
            raise ValueError("模型的 vocab_size 与引擎词表不一致")
        model_list = (CombatModel(config.models.combat).to(device), ResourceModel(config.models.resource).to(device),
                      MapPolicyModel(vocab, config.models.map).to(device))
        parameters = {role.value: sum(p.numel() for p in model.parameters()) for role, model in zip(ModelRole, model_list)}
        trainer = RoutedPPOTrainer(*model_list, config=config.ppo, seed=rng.getrandbits(32), bf16=config.runtime.bf16)
        if state:
            progress = restore_experiment(state, trainer, schedule, rng, vocabulary_hash)
            del state
        if args.groups_per_iteration is not None:
            schedule.groups_per_iteration = args.groups_per_iteration
        if args.pause_auto_lr is not None:
            schedule.paused = args.pause_auto_lr
        for assignment in args.learning_rate:
            try:
                role, rate = assignment.split("=", 1)
                schedule.set_manual_rate(trainer, ModelRole(role), float(rate))
            except ValueError as error:
                parser.error(str(error))

        collector = GroupRolloutCollector(env, k=config.rollout.group_size, reward_config=config.reward,
                                          options=rollout_options, game_mode=config.game.mode)
        evaluator = RoutedRolloutCollector(env, rollout_options)
        for index in range(args.iterations):
            started, cpu_started = perf_counter(), process_time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            groups_used = schedule.groups_per_iteration
            result = trainer.run_iteration(collector, seeds(rng, groups_used), character=config.game.character,
                                           ascension=config.game.ascension, policy_seed=rng.getrandbits(32),
                                           observed_win_rate=progress.observed_win_rate)
            profile = collector.profile
            progress.observed_win_rate = result.win_rate
            progress.reward_alpha = result.groups[0].batch.episodes[0].terminal_reward.alpha
            changes = schedule.step(trainer, result.stats, alpha=progress.reward_alpha)
            evaluation = None
            every = config.evaluation.every_iterations
            if every and trainer.training_step % every == 0:
                evaluation = evaluate(config, evaluator, trainer)
                progress.evaluation_interactions += evaluation["interactions"]
            elapsed = perf_counter() - started
            cpu_cores = (process_time() - cpu_started) / elapsed
            if device.type == "cuda":
                progress.gpu_hours += elapsed / 3600
            if trainer.training_step % config.runtime.checkpoint_every == 0 or index + 1 == args.iterations:
                save_experiment(output, config, trainer, schedule, progress, rng, vocabulary_hash)

            line = json.dumps({"iteration": trainer.training_step, "versions": asdict(result.versions),
                               "training_interactions": trainer.environment_interactions,
                               "environment_interactions": trainer.environment_interactions + progress.evaluation_interactions,
                               "training_win_rate": progress.observed_win_rate, "reward_alpha": progress.reward_alpha,
                               "training_floor_distribution": result.sil.current_final_floors, "evaluation": evaluation,
                               "rollout_groups": groups_used, "next_rollout_groups": schedule.groups_per_iteration,
                               "optimizer_steps": {role.value: count for role, count in trainer._optimizer_steps.items()},
                               "elapsed_seconds": elapsed, "learner_cpu_cores": cpu_cores,
                               "gpu_hours": progress.gpu_hours, **gpu_summary(device), "parameters": parameters,
                               "bf16": config.runtime.bf16, "environment_steps_per_second": profile.interactions / profile.seconds,
                               "rollout": asdict(profile), "combat_sil": asdict(result.sil), "lr_changes": changes,
                               "lr_pause_remaining": schedule.pause_remaining,
                               "models": {role.value: asdict(stats) | {"learning_rate": trainer.learning_rate(role)}
                                          for role, stats in result.stats.items()}}, allow_nan=False)
            print(line, flush=True)
            if args.log:
                with args.log.open("a", encoding="utf-8") as file:
                    file.write(line + "\n")
            del result


if __name__ == "__main__":
    main()

"""Run or resume a three-policy STS2 experiment."""
import argparse
import hashlib
import json
import sys
import tomllib
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import count
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_routed import MapTrainingCurve, card_reward_metrics, evaluate, floor_pass_rates, seeds
from sts2env import EntityVocabulary, VecEnv
from sts2rl.decision_router import ModelRole
from sts2rl.entity_models import CombatModel, ResourceModel, ResourceModelConfig
from sts2rl.group_rollout import GroupRolloutCollector
from sts2rl.map_policy import MapPolicyModel
from sts2rl.map_training import OfflinePlans
from sts2rl.plateau import PlateauSchedule
from sts2rl.routed_checkpoint import RoutedCheckpointStore, resolve_checkpoints
from sts2rl.routed_experiment import (ExperimentConfig, ExperimentProgress, read_experiment,
                                       reset_map_state, restore_experiment, save_experiment)
from sts2rl.routed_rollout import RoutedRolloutCollector
from sts2rl.routed_trainer import RoutedPPOConfig, RoutedPPOTrainer
from sts2rl.terminal_reward import TerminalRewardConfig


def advance_reward_gate(reward: TerminalRewardConfig, evaluation: dict, threshold: float | None,
                        *, act2_clear_threshold: float | None = None) -> TerminalRewardConfig:
    if evaluation["complete"] != evaluation["requested"] or reward.require_act2_clear:
        return reward
    if reward.min_act2_combat_wins or reward.max_act2_boss_remaining_hp_ratio is not None:
        if act2_clear_threshold is not None and evaluation["act2_clear_rate"] >= act2_clear_threshold:
            return replace(reward, require_act1_clear=False, min_act2_combat_wins=0, require_act2_clear=True,
                           max_act2_boss_remaining_hp_ratio=None)
        return reward
    if threshold is None:
        return reward
    if reward.require_act1_clear:
        if evaluation["act2_three_win_rate"] >= threshold:
            return replace(reward, require_act1_clear=False, min_act2_combat_wins=3)
    elif evaluation["act1_clear_rate"] > threshold:
        return replace(reward, require_act1_clear=True)
    return reward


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
    stop = parser.add_mutually_exclusive_group(required=True)
    stop.add_argument("--iterations", type=int, help="Number of additional training rounds")
    stop.add_argument("--target-training-steps", type=int,
                      help="Stop after a complete round reaches this cumulative training environment step count")
    stop.add_argument("--map-offline", action="store_true",
                      help="Evaluate fresh games, train Map on those plans, save latest and exit")
    stop.add_argument("--initialize-only", action="store_true",
                      help="Save the initial checkpoint on CPU without running rollouts or PPO")
    parser.add_argument("--config", type=Path, help="Unified experiment TOML")
    parser.add_argument("--resume", type=Path, help="Resume from a routed experiment checkpoint")
    parser.add_argument("--output", type=Path, help="Override the latest checkpoint file")
    parser.add_argument("--checkpoint-dir", type=Path, help="Override the checkpoint root directory")
    parser.add_argument("--log", type=Path, help="Append per-round metrics to a JSONL file")
    parser.add_argument("--ppo-config", type=Path, help="Legacy PPO-only TOML override for a fresh run")
    parser.add_argument("--learning-rate", action="append", default=[], metavar="ROLE=RATE")
    parser.add_argument("--pause-auto-lr", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--groups-per-iteration", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--character")
    parser.add_argument("--ascension", type=int,
                        help="Set training ascension, including on resume. Omit to keep the configured level.")
    parser.add_argument("--device")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="Use BF16 autocast for all routed rollout and training forwards")
    parser.add_argument("--map-rollout-device", help="Override only the frozen Map policy's rollout device")
    parser.add_argument("--map-cuda-graphs", action=argparse.BooleanOptionalAction, default=None,
                        help="Capture fixed-shape Map path encoders during CUDA rollout")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reward-alpha", type=float)
    parser.add_argument("--binary-win-rate-threshold", type=float)
    parser.add_argument("--min-act2-combat-wins", type=int,
                        help="Require this many Act 2 combat wins for the original terminal reward (0 disables)")
    parser.add_argument("--evaluation-every-iterations", type=int,
                        help="Override periodic evaluation interval (0 disables)")
    parser.add_argument("--resource-only", action="store_true", help="Freeze Combat and Map, including Combat SIL")
    parser.add_argument("--reinitialize-resource", action="store_true",
                        help="Start Resource with fresh weights and optimizer when resuming")
    parser.add_argument("--reinitialize-map", action="store_true",
                        help="Import Combat and Resource from a checkpoint, initialize Map g2 from scratch")
    parser.add_argument("--map-config", type=Path, help="Override [models.map] and [map_training] for a new Map")
    parser.add_argument("--freeze-map", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint", action="store_true", help="Unfreeze Combat and Resource on resume")
    parser.add_argument("--map-only", action="store_true", help="Freeze Combat and Resource, train Map g2")
    parser.add_argument("--map-offline-episodes", type=int, help="Override the number of fresh games per offline run")
    parser.add_argument("--random-map", action="store_true", help="Use uniform random map moves for --map-offline only")
    parser.add_argument("--evaluation-ascension", type=int, help="Difficulty for evaluation and offline Map collection")
    parser.add_argument("--map-offline-epochs", type=int, help="Passes over the current collection (1)")
    parser.add_argument("--map-offline-after-snapshot", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    if args.random_map and not args.map_offline:
        parser.error("--random-map requires --map-offline")
    if args.map_offline and (args.freeze_map or args.resource_only or args.reinitialize_resource):
        parser.error("--map-offline updates Map only")
    if any(n is not None and n < 1 for n in (args.map_offline_episodes, args.map_offline_epochs)):
        parser.error("Map offline episodes and epochs must be positive")
    if args.reinitialize_map:
        if not args.resume or not (args.checkpoint_dir or args.output):
            parser.error("--reinitialize-map needs --resume and a new --checkpoint-dir or --output")
        if args.reinitialize_resource:
            parser.error("Map migration retains the existing Resource model")
        destination = args.output or args.checkpoint_dir / ("initial.pt" if args.initialize_only else "latest.pt")
        if destination.exists() or (args.checkpoint_dir and args.checkpoint_dir.resolve() == args.resume.resolve().parent):
            parser.error("Choose a new destination for the Map g2 branch")
    if args.map_config and args.resume and not args.reinitialize_map:
        parser.error("--map-config only applies to new planners")
    if (sum((args.map_only, args.resource_only, args.joint)) > 1 or (args.map_only and args.freeze_map)
            or (args.resource_only and args.freeze_map is False)):
        parser.error("Conflicting frozen roles")

    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations 必须为正数")
    if args.target_training_steps is not None and args.target_training_steps < 1:
        parser.error("--target-training-steps 必须为正数")
    if args.min_act2_combat_wins is not None and args.min_act2_combat_wins < 0:
        parser.error("--min-act2-combat-wins 必须为非负整数")
    if args.evaluation_every_iterations is not None and args.evaluation_every_iterations < 0:
        parser.error("--evaluation-every-iterations 必须为非负整数")
    if args.reinitialize_resource and args.resume is None:
        parser.error("--reinitialize-resource 需要 --resume")
    if args.initialize_only and args.checkpoint_dir is None and args.output is None:
        parser.error("--initialize-only 需要显式指定新的 --checkpoint-dir 或 --output")
    if args.resume and any(x is not None for x in (args.config, args.ppo_config, args.character, args.group_size,
                                                   args.seed, args.reward_alpha, args.binary_win_rate_threshold)):
        parser.error("恢复时从检查点读取角色、模型、种子、组大小和目标配置")
    if args.config and args.ppo_config:
        parser.error("使用 --config 时在同一份 TOML 内设置 PPO")

    state = read_experiment(args.resume, migrate_map=args.reinitialize_map) if args.resume else None
    config = (ExperimentConfig.from_dict(state["experiment_config"]) if state else
              ExperimentConfig.from_toml(args.config) if args.config else ExperimentConfig())
    if args.reinitialize_map:
        defaults = ExperimentConfig()
        config = replace(config, models=replace(config.models, map=defaults.models.map),
                         map_training=replace(defaults.map_training, move_discount=config.map_training.move_discount),
                         checkpoint=replace(config.checkpoint, directory=None, latest_path=None, backup_dir="backups",
                                            snapshot_dir="snapshots", best_dir=".", milestone_dir="milestones"))
    if args.map_config:
        with args.map_config.open("rb") as f:
            settings = tomllib.load(f)
        config = replace(config, models=replace(config.models, map=replace(config.models.map, **settings.get("models", {}).get("map", {}))),
                         map_training=replace(config.map_training, **settings.get("map_training", {})))
    offline_overrides = {name: getattr(args, "map_" + name)
                         for name in ("offline_episodes", "offline_epochs", "offline_after_snapshot")
                         if getattr(args, "map_" + name) is not None}
    # A one-off cold start may use a larger collection than future million-step runs.
    manual_episodes = offline_overrides.pop("offline_episodes", None) if args.map_offline else None
    config = replace(config, map_training=replace(config.map_training, **offline_overrides))
    try:
        checkpoint_config = resolve_checkpoints(config.checkpoint, directory=args.checkpoint_dir,
                                                output=args.output, resume=args.resume)
    except ValueError as error:
        parser.error(str(error))
    config = replace(config,
                     checkpoint=checkpoint_config,
                     evaluation=replace(config.evaluation, **{k: v for k, v in (
                         ("every_iterations", args.evaluation_every_iterations),
                         ("ascension", args.evaluation_ascension)) if v is not None}),
                     game=replace(config.game, **{name: getattr(args, name) for name in ("character", "ascension")
                                                   if getattr(args, name) is not None}),
                     rollout=replace(config.rollout, **{name: getattr(args, name) for name in ("envs", "group_size", "groups_per_iteration")
                                                         if getattr(args, name) is not None}),
                     runtime=replace(config.runtime, **{name: getattr(args, name) for name in
                                     ("seed", "device", "threads", "bf16", "map_rollout_device", "map_cuda_graphs")
                                                         if getattr(args, name) is not None}),
                     reward=replace(config.reward, **{name: val for name, val in (("alpha", args.reward_alpha),
                                                     ("binary_win_rate_threshold", args.binary_win_rate_threshold),
                                                     ("min_act2_combat_wins", args.min_act2_combat_wins)) if val is not None}),
                     ppo=RoutedPPOConfig.from_toml(args.ppo_config) if args.ppo_config else config.ppo)
    if args.reinitialize_resource:
        resource_config = ResourceModelConfig(**(asdict(config.models.resource) | {"extended_observation": True}))
        config = replace(config, models=replace(config.models, resource=resource_config))
    device = torch.device("cpu" if args.initialize_only else config.runtime.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("训练需要可用的 CPU 或 CUDA PyTorch")
    map_rollout_device = (torch.device(config.runtime.map_rollout_device)
                          if config.runtime.map_rollout_device is not None and not args.initialize_only else device)
    map_cuda_graphs = config.runtime.map_cuda_graphs and not args.initialize_only
    if map_rollout_device.type not in ("cpu", "cuda") or (
        map_rollout_device.type == "cuda" and not torch.cuda.is_available()
    ):
        parser.error("Map 采样需要可用的 CPU 或 CUDA PyTorch")
    if map_cuda_graphs and map_rollout_device.type != "cuda":
        parser.error("--map-cuda-graphs 需要 Map 在 CUDA 上采样")
    if config.runtime.bf16:
        for target in dict.fromkeys((device, map_rollout_device)):
            if target.type == "cuda":
                with torch.cuda.device(target):
                    if not torch.cuda.is_bf16_supported(including_emulation=False):
                        parser.error(f"{target} 不支持原生 BF16，请传入 --no-bf16")

    rng = Random(config.runtime.seed)
    torch.set_num_threads(config.runtime.threads)
    torch.manual_seed(rng.getrandbits(32))
    schedule = PlateauSchedule(config.schedule, config.rollout.groups_per_iteration)
    progress = ExperimentProgress()
    rollout_options = config.rollout.options(config.runtime.bf16)
    frozen_roles = {ModelRole(role) for role in state.get("frozen_roles", ())} if state else set()
    if args.resource_only:
        frozen_roles = {ModelRole.COMBAT, ModelRole.MAP}
    elif args.map_only:
        frozen_roles = {ModelRole.COMBAT, ModelRole.RESOURCE}
    else:
        if args.joint:
            frozen_roles.clear()
        freeze_map = config.map_training.frozen if args.freeze_map is None else args.freeze_map
        if freeze_map:
            frozen_roles.add(ModelRole.MAP)
        else:
            frozen_roles.discard(ModelRole.MAP)
    if args.map_offline and ModelRole.MAP in frozen_roles:
        parser.error("Map is frozen in this checkpoint. Pass --no-freeze-map to enable offline training")
    config = replace(config, map_training=replace(config.map_training, frozen=ModelRole.MAP in frozen_roles))
    frozen_roles = frozenset(frozen_roles)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)

    with (nullcontext() if args.initialize_only else VecEnv(config.rollout.envs,
                                                            compact=config.rollout.compact_observations)) as env:
        if env is None:
            vocab_path = Path(__file__).resolve().parents[1] / "engine" / "catalog" / "vocab.txt"
            vocab = EntityVocabulary(tuple(vocab_path.read_text(encoding="utf-8").splitlines()), {})
        else:
            vocab = env.envs[0].entity_vocabulary()
        vocabulary_hash = hashlib.sha256("\n".join(vocab.keys).encode("utf-8")).hexdigest()
        if any(model.vocab_size != len(vocab) for model in (config.models.combat, config.models.resource)):
            raise ValueError("模型的 vocab_size 与引擎词表不一致")
        model_list = (CombatModel(config.models.combat).to(device), ResourceModel(config.models.resource).to(device),
                      MapPolicyModel(vocab, config.models.map).to(device))
        parameters = {role.value: sum(p.numel() for p in model.parameters()) for role, model in zip(ModelRole, model_list)}
        trainer = RoutedPPOTrainer(*model_list, config=config.ppo, map_training=config.map_training, seed=rng.getrandbits(32),
                                   map_rollout_device=map_rollout_device, map_cuda_graphs=map_cuda_graphs,
                                   bf16=config.runtime.bf16, frozen_roles=frozen_roles)
        if state:
            if args.reinitialize_map:
                reset_map_state(state, trainer)
            state["frozen_roles"] = sorted(role.value for role in frozen_roles)
            state["map_training"].update(offline_overrides, frozen=config.map_training.frozen)
            if args.reinitialize_resource:
                fresh = trainer.state_dict()
                for key in ("models", "model_configs", "optimizers", "optimizer_steps", "rng", "versions"):
                    state[key]["resource"] = fresh[key]["resource"]
                state["scheduler"]["states"]["resource"] = asdict(schedule.states[ModelRole.RESOURCE])
            progress = restore_experiment(state, trainer, schedule, rng, vocabulary_hash)
            del state
        if rollout_options.card_reward_skip_enabled and ModelRole.RESOURCE not in trainer.frozen_roles:
            parser.error("抓牌改跳过只用于冻结 Resource 的实验")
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

        try:
            checkpoints = RoutedCheckpointStore(config, trainer, schedule, progress, rng, vocabulary_hash, log=args.log)
        except ValueError as error:
            parser.error(str(error))
        if args.initialize_only:
            initial = checkpoints.latest if args.output else checkpoints.latest.with_name("initial.pt")
            if initial.exists():
                parser.error(f"初始检查点已存在：{initial}")
            save_experiment(initial, config, trainer, schedule, progress, rng, vocabulary_hash)
            print(initial)
            return

        collector = GroupRolloutCollector(env, k=config.rollout.group_size, reward_config=config.reward,
                                          options=rollout_options, game_mode=config.game.mode)
        evaluator = RoutedRolloutCollector(env, rollout_options, random_map=args.random_map)
        if config.evaluation.evaluate_initial and trainer.training_step == 0 and progress.last_evaluation is None:
            progress.evaluation_pending = True
            progress.evaluation_step_threshold = 0
        checkpoints.save_initial()

        def run_evaluation() -> tuple[dict, float, float]:
            nonlocal config
            started, cpu_started = perf_counter(), process_time()
            threshold = progress.evaluation_step_threshold
            snapshot_eval = (threshold is not None and threshold > 0
                             and threshold % config.checkpoint.snapshot_interval_steps == 0)
            offline_batch = args.map_offline or (snapshot_eval and config.map_training.offline_after_snapshot)
            offline = offline_batch and ModelRole.MAP not in trainer.frozen_roles
            spec = (replace(config.evaluation, episodes=manual_episodes or config.map_training.offline_episodes)
                    if offline_batch else config.evaluation)
            versions = trainer.policies.versions
            root = Path(config.checkpoint.directory)
            root.mkdir(parents=True, exist_ok=True)
            with (OfflinePlans(versions.map, root) if offline else nullcontext()) as plans:
                result = evaluate(replace(config, evaluation=spec), evaluator, trainer,
                                  vocab if offline_batch or threshold is not None else None, plans=plans)
                elapsed = perf_counter() - started
                if threshold is not None or offline_batch:
                    if result["complete"] != result["requested"]:
                        raise RuntimeError(f"评估只完成 {result['complete']}/{result['requested']} 局，未更新 Map")
                    result.update(threshold_training_interactions=threshold,
                                  training_interactions=trainer.environment_interactions,
                                  iteration=trainer.training_step, elapsed_seconds=elapsed)
                    gate_threshold = config.evaluation.reward_gate_threshold
                    act2_clear_threshold = config.evaluation.act2_clear_gate_threshold
                    if threshold is not None and (gate_threshold is not None or act2_clear_threshold is not None):
                        reward = advance_reward_gate(config.reward, result, gate_threshold,
                                                     act2_clear_threshold=act2_clear_threshold)
                        result.update(reward_gate_before=config.reward.gate(), reward_gate_after=reward.gate())
                        config = replace(config, reward=reward)
                        collector.reward_config = reward
                        checkpoints.config = config
                if device.type == "cuda":
                    progress.gpu_hours += elapsed / 3600
                checkpoints.save_evaluation(result, offline=offline)
                if offline:
                    fit_started = perf_counter()
                    curve = None
                    if snapshot_eval:
                        curve = MapTrainingCurve(
                            episodes=spec.episodes, threshold=threshold, seed=result["sampling_seed"],
                            start_step=trainer._optimizer_steps[ModelRole.MAP], start_samples=trainer.map_samples,
                            output=root / "evaluations" / f"map-training-loss-{threshold:012d}.json")
                    stats = trainer.train_map_offline(plans, versions, curve=curve)
                    fit_seconds = perf_counter() - fit_started
                    if device.type == "cuda":
                        progress.gpu_hours += fit_seconds / 3600
                    report = {"threshold": threshold, "episodes": spec.episodes, "sampling_seed": result["sampling_seed"],
                              "source_versions": asdict(versions), "map_policy": result["map_policy"],
                              "versions": asdict(trainer.policies.versions), "training_seconds": fit_seconds,
                              "optimizer_steps": trainer._optimizer_steps[ModelRole.MAP],
                              "cumulative_samples": trainer.map_samples, **asdict(stats)}
                    if curve is not None:
                        report["training_curve"] = curve.report
                    checkpoints.save_map_offline(report)
                    print(json.dumps({"map_offline": report}, allow_nan=False), file=sys.stderr, flush=True)
            return progress.last_evaluation, perf_counter() - started, process_time() - cpu_started

        if args.map_offline or progress.evaluation_pending:
            evaluation, _, _ = run_evaluation()
            if args.map_offline:
                line = json.dumps({"iteration": trainer.training_step, "evaluation": evaluation,
                                   "map_offline": progress.last_map_offline}, allow_nan=False)
                print(line, flush=True)
                if args.log:
                    with args.log.open("a", encoding="utf-8") as file:
                        file.write(line + "\n")
                return
        iterations = range(args.iterations) if args.iterations is not None else count()
        for _ in iterations:
            if args.target_training_steps is not None and trainer.environment_interactions >= args.target_training_steps:
                break
            started, cpu_started = perf_counter(), process_time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            groups_used = schedule.groups_per_iteration
            previous_steps = trainer.environment_interactions
            training_reward = config.reward
            result = trainer.run_iteration(collector, seeds(rng, groups_used), character=config.game.character,
                                           ascension=config.game.ascension, policy_seed=rng.getrandbits(32),
                                           observed_win_rate=progress.observed_win_rate)
            profile = collector.profile
            progress.observed_win_rate = result.win_rate
            progress.reward_alpha = result.groups[0].batch.episodes[0].terminal_reward.alpha
            changes = schedule.step(trainer, result.stats, alpha=progress.reward_alpha)
            every = config.evaluation.every_iterations
            every_steps = config.evaluation.every_training_steps
            threshold = trainer.environment_interactions // every_steps * every_steps if every_steps else 0
            progress.evaluation_step_threshold = threshold if threshold > previous_steps else None
            progress.evaluation_pending = (progress.evaluation_step_threshold is not None
                                           or bool(every and trainer.training_step % every == 0))
            elapsed, cpu_elapsed = perf_counter() - started, process_time() - cpu_started
            if device.type == "cuda":
                progress.gpu_hours += elapsed / 3600
            checkpoints.save_iteration(previous_steps)
            evaluation = None
            offline_before = progress.last_map_offline
            if progress.evaluation_pending:
                evaluation, evaluation_elapsed, evaluation_cpu_elapsed = run_evaluation()
                elapsed += evaluation_elapsed
                cpu_elapsed += evaluation_cpu_elapsed
            cpu_cores = cpu_elapsed / elapsed
            episodes = [episode for group in result.groups for episode in group.batch.episodes]
            finals = [episode.final_observation for episode in episodes]
            act2_combat_wins = Counter(episode.act2_combat_wins for episode in episodes)
            act1_clear_rate = sum(obs.act >= 1 or obs.victory for obs in finals) / len(finals)
            act2_clear_rate = sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals)
            hp_limit = training_reward.max_act2_boss_remaining_hp_ratio
            boss_health_metrics = {}
            if hp_limit is not None:
                outcomes = [episode.terminal_reward.result for episode in episodes]
                boss_health_metrics = {
                    "training_act2_boss_hp_losses_recorded": sum(row.act2_boss_health is not None for row in outcomes),
                    "training_act2_boss_hp_gate_passed": sum(row.reaches_act2_boss_hp_ratio(hp_limit) for row in outcomes),
                }

            line = json.dumps({"iteration": trainer.training_step, "versions": asdict(trainer.policies.versions),
                               "online_versions": asdict(result.versions), "map_samples": trainer.map_samples,
                               "map_offline": progress.last_map_offline if progress.last_map_offline is not offline_before else None,
                               "frozen_roles": sorted(role.value for role in trainer.frozen_roles),
                               "training_interactions": trainer.environment_interactions,
                               "environment_interactions": trainer.environment_interactions + progress.evaluation_interactions,
                               "training_win_rate": progress.observed_win_rate, "reward_alpha": progress.reward_alpha,
                               "training_episodes": len(finals),
                               "training_act1_clear_rate": act1_clear_rate, "training_act2_clear_rate": act2_clear_rate,
                               **training_reward.gate(),
                               **boss_health_metrics,
                               "training_act2_combat_wins": dict(act2_combat_wins),
                               "training_final_floors": [obs.floor for obs in finals],
                               "training_floor_pass_rates": floor_pass_rates(finals),
                               "training_floor_distribution": result.sil.current_final_floors, "evaluation": evaluation,
                               "card_rewards": card_reward_metrics(result.groups, vocab),
                               "card_reward_pick_to_skip_by_group": [group.batch.episodes[0].card_reward_pick_to_skip_probability
                                                                     for group in result.groups],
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

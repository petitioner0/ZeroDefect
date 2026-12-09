"""Run or resume a three-policy STS2 experiment."""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import count
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env import ActionKind, DecisionKind, EntityVocabulary, Obs, VecEnv
from sts2rl.decision_router import ModelRole
from sts2rl.entity_models import CombatModel, ResourceModel, ResourceModelConfig
from sts2rl.group_rollout import GroupRollout, GroupRolloutCollector
from sts2rl.map_policy import MapPolicyModel
from sts2rl.plateau import PlateauSchedule
from sts2rl.routed_checkpoint import RoutedCheckpointStore, resolve_checkpoints
from sts2rl.routed_experiment import ExperimentConfig, ExperimentProgress, read_experiment, restore_experiment, save_experiment
from sts2rl.routed_rollout import EpisodeTrajectory, RoutedRolloutCollector, StepType, policy_sampling_seeds
from sts2rl.routed_trainer import RoutedPPOConfig, RoutedPPOTrainer
from sts2rl.terminal_reward import GameResult, TerminalRewardConfig


def seeds(rng: Random, count: int) -> list[str]:
    drawn = dict.fromkeys(rng.getrandbits(48) for _ in range(count))
    while len(drawn) < count:
        drawn[rng.getrandbits(48)] = None
    return [f"{seed:012X}" for seed in drawn]


def card_reward_metrics(groups: Sequence[GroupRollout], vocab: EntityVocabulary) -> dict:
    return reward_cards((episode for group in groups for episode in group.batch.episodes), vocab)


def reward_cards(episodes: Iterable[EpisodeTrajectory], vocab: EntityVocabulary) -> dict:
    offered = Counter()
    picked = Counter()
    alternatives = Counter()
    for episode in episodes:
        for step in episode.steps:
            obs = step.observation
            if obs.decision != DecisionKind.CARD_REWARD:
                continue
            actions = obs.actions
            # Reward rows reference the offered card entity. Their own content ID can be PAD.
            cards = {}
            for action in actions:
                if action.kind == ActionKind.PICK_CARD_REWARD:
                    content_id = obs.entity(action.source).content_id if action.source is not None else action.content_id
                    cards[action.action_index] = vocab.key_for(content_id or vocab.UNKNOWN)
            offered.update(set(cards.values()))
            choice = actions[step.action_index]
            if choice.kind == ActionKind.PICK_CARD_REWARD:
                picked[cards[step.action_index]] += 1
            else:
                alternatives[vocab.key_for(choice.content_id)] += 1
    total_picked = picked.total()
    decisions = total_picked + alternatives.total()
    return {"decisions": decisions, "picked": total_picked, "pick_rate": total_picked / decisions if decisions else None,
            "alternatives": dict(sorted(alternatives.items())),
            "cards": {key: {"offered": count, "picked": picked[key], "pick_rate": picked[key] / count}
                      for key, count in sorted(offered.items())}}


def floor_pass_rates(finals: Sequence[Obs]) -> dict:
    exits = Counter(obs.floor for obs in finals)
    wins = Counter(obs.floor for obs in finals if obs.victory)
    reached = len(finals) - sum(count for floor, count in exits.items() if floor < 1)
    rates = {}
    for floor in range(1, max(exits, default=0) + 1):
        cleared = reached - exits[floor] + wins[floor]
        rates[floor] = {"reached": reached, "cleared": cleared, "reach_rate": reached / len(finals),
                        "pass_rate": cleared / len(finals), "pass_if_reached": cleared / reached}
        reached -= exits[floor]
    return rates


def resource_choices(episodes: Iterable[EpisodeTrajectory], vocab: EntityVocabulary) -> dict:
    offered, chosen, forced = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    decisions, multi_option = Counter(), Counter()
    for episode in episodes:
        for step in episode.steps:
            obs = step.observation
            if (step.step_type != StepType.ENVIRONMENT or step.model != ModelRole.RESOURCE
                    or obs.decision == DecisionKind.CARD_REWARD):
                continue
            keys = []
            for action in obs.actions:
                content = obs.entity(action.source).content_id if action.source is not None else action.content_id
                if content in (0, vocab.UNKNOWN):
                    content = action.content_id
                detail = (vocab.key_for(content) if content not in (0, vocab.UNKNOWN)
                          else obs.labels[action.action_index] if obs.labels else vocab.key_for(vocab.UNKNOWN))
                keys.append(f"{action.kind.name}:{detail}")
            context = obs.decision.name
            choice = keys[step.action_index]
            decisions[context] += 1
            multi_option[context] += len(keys) > 1
            offered[context].update(set(keys))
            chosen[context][choice] += 1
            if len(keys) == 1:
                forced[context][choice] += 1
    return {context: {"decisions": decisions[context], "multi_option_decisions": multi_option[context],
                      "options": {key: {"offered": count, "chosen": chosen[context][key],
                                        "forced": forced[context][key], "choice_rate": chosen[context][key] / count}
                                  for key, count in sorted(options.items())}}
            for context, options in sorted(offered.items())}


def evaluate(config: ExperimentConfig, collector: RoutedRolloutCollector, trainer: RoutedPPOTrainer,
             vocab: EntityVocabulary | None = None) -> dict:
    game, spec = config.game, config.evaluation
    rng = Random(spec.seed)
    ascension = game.ascension if spec.ascension is None else spec.ascension
    requests = [{"mode": "run", "character": game.character, "ascension": ascension,
                 "game_mode": game.mode, "seed": seed, "labels": vocab is not None} for seed in seeds(rng, spec.episodes)]
    policies = trainer.policies
    policy_seeds = policy_sampling_seeds(spec.episodes, rng.getrandbits(32))
    rollout = collector.collect(requests, policies, policy_seeds=policy_seeds)
    completed = [episode for episode in rollout.episodes
                 if episode.termination == "game_over" and episode.final_observation is not None]
    finals = [episode.final_observation for episode in completed]
    complete = len(finals) == spec.episodes
    result = {"versions": asdict(policies.versions), "complete": len(finals), "requested": spec.episodes,
            "ascension": ascension, "win_rate": sum(obs.victory for obs in finals) / len(finals) if complete else None,
            "act1_clear_rate": sum(obs.act >= 1 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act3_reach_rate": sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act2_clear_rate": sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act2_three_win_rate": sum(episode.act2_combat_wins >= 3 for episode in completed) / len(finals)
            if complete else None,
            "floor_distribution": dict(Counter(obs.floor for obs in finals)),
            "floor_pass_rates": floor_pass_rates(finals),
            "interactions": collector.profile.interactions}
    if config.rollout.options(config.runtime.bf16).card_reward_skip_enabled:
        result.update(card_reward_picks_eligible_for_skip=collector.profile.card_reward_picks_eligible_for_skip,
                      card_reward_forced_skips=collector.profile.card_reward_forced_skips)
    if vocab is not None:
        result.update(card_rewards=reward_cards(rollout.episodes, vocab),
                      resource_choices=resource_choices(rollout.episodes, vocab),
                      episodes=[{"seed": request["seed"], "policy_seed": policy_seed,
                                 "termination": episode.termination, "error": episode.error,
                                 "final_floor": final.floor if final is not None else None,
                                 "act": final.act if final is not None else None,
                                 "victory": final.victory if final is not None else None,
                                 "act2_combat_wins": episode.act2_combat_wins,
                                 "card_reward_pick_to_skip_probability": episode.card_reward_pick_to_skip_probability}
                                for request, policy_seed, episode in zip(requests, policy_seeds, rollout.episodes, strict=True)
                                for final in (episode.final_observation,)])
    hp_limit = config.reward.max_act2_boss_remaining_hp_ratio
    if hp_limit is not None:
        health = [obs.act2_boss_health_at_loss for obs in finals]
        gated = [GameResult(obs.floor, obs.victory, act2_cleared=obs.act >= 2, act2_boss_health=boss)
                 for obs, boss in zip(finals, health, strict=True)]
        result.update(act2_boss_hp_gate_pass_rate=sum(row.reaches_act2_boss_hp_ratio(hp_limit) for row in gated) / len(finals)
                      if complete else None,
                      act2_boss_hp_losses_recorded=sum(boss is not None for boss in health))
        if vocab is not None:
            for entry, episode in zip(result["episodes"], rollout.episodes, strict=True):
                final = episode.final_observation
                entry["act2_boss_health_at_loss"] = final.act2_boss_health_at_loss if final is not None else None
    return result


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
    parser.add_argument("--ascension", type=int)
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
    args = parser.parse_args()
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
    if args.resume and any(x is not None for x in (args.config, args.ppo_config, args.character, args.ascension,
                                                   args.group_size, args.seed, args.reward_alpha, args.binary_win_rate_threshold)):
        parser.error("恢复时从检查点读取游戏、模型、种子、组大小和目标配置")
    if args.config and args.ppo_config:
        parser.error("使用 --config 时在同一份 TOML 内设置 PPO")

    state = read_experiment(args.resume) if args.resume else None
    config = (ExperimentConfig.from_dict(state["experiment_config"]) if state else
              ExperimentConfig.from_toml(args.config) if args.config else ExperimentConfig())
    try:
        checkpoint_config = resolve_checkpoints(config.checkpoint, directory=args.checkpoint_dir,
                                                output=args.output, resume=args.resume)
    except ValueError as error:
        parser.error(str(error))
    config = replace(config,
                     checkpoint=checkpoint_config,
                     evaluation=replace(config.evaluation, every_iterations=args.evaluation_every_iterations)
                     if args.evaluation_every_iterations is not None else config.evaluation,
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
    frozen_roles = frozenset((ModelRole.COMBAT, ModelRole.MAP)) if args.resource_only else frozenset()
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
        trainer = RoutedPPOTrainer(*model_list, config=config.ppo, seed=rng.getrandbits(32),
                                   map_rollout_device=map_rollout_device, map_cuda_graphs=map_cuda_graphs,
                                   bf16=config.runtime.bf16, frozen_roles=frozen_roles)
        if state:
            if args.resource_only:
                state["frozen_roles"] = sorted(role.value for role in frozen_roles)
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
        evaluator = RoutedRolloutCollector(env, rollout_options)
        if config.evaluation.evaluate_initial and trainer.training_step == 0 and progress.last_evaluation is None:
            progress.evaluation_pending = True
            progress.evaluation_step_threshold = 0
        checkpoints.save_initial()

        def run_evaluation() -> tuple[dict, float, float]:
            nonlocal config
            started, cpu_started = perf_counter(), process_time()
            threshold = progress.evaluation_step_threshold
            result = evaluate(config, evaluator, trainer, vocab if threshold is not None else None)
            elapsed, cpu_elapsed = perf_counter() - started, process_time() - cpu_started
            if threshold is not None:
                if result["complete"] != result["requested"]:
                    raise RuntimeError(f"{threshold:,} 步评估只完成 {result['complete']}/{result['requested']} 局")
                result.update(threshold_training_interactions=threshold,
                              training_interactions=trainer.environment_interactions,
                              iteration=trainer.training_step, elapsed_seconds=elapsed)
                gate_threshold = config.evaluation.reward_gate_threshold
                act2_clear_threshold = config.evaluation.act2_clear_gate_threshold
                if gate_threshold is not None or act2_clear_threshold is not None:
                    reward = advance_reward_gate(config.reward, result, gate_threshold,
                                                 act2_clear_threshold=act2_clear_threshold)
                    result.update(reward_gate_before=config.reward.gate(), reward_gate_after=reward.gate())
                    config = replace(config, reward=reward)
                    collector.reward_config = reward
                    checkpoints.config = config
            if device.type == "cuda":
                progress.gpu_hours += elapsed / 3600
            checkpoints.save_evaluation(result)
            return result, elapsed, cpu_elapsed

        if progress.evaluation_pending:
            run_evaluation()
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

            line = json.dumps({"iteration": trainer.training_step, "versions": asdict(result.versions),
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

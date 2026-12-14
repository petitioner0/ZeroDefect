"""Evaluate a three-policy checkpoint and report routed evaluation metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env import ActionKind, DecisionKind, EntityVocabulary, Obs, VecEnv
from sts2rl.decision_router import ModelRole
from sts2rl.entity_models import CombatModel, ResourceModel
from sts2rl.group_rollout import GroupRollout
from sts2rl.map_planning import PlanningRules
from sts2rl.map_policy import HEADS, MapPolicyModel
from sts2rl.map_training import OfflinePlans, targets
from sts2rl.routed_experiment import ExperimentConfig, _atomic_write, read_experiment
from sts2rl.routed_rollout import (
    EpisodeTrajectory, PolicyVersions, RolloutPolicies, RoutedRolloutCollector, policy_sampling_seeds,
)
from sts2rl.routed_trainer import RoutedPPOTrainer
from sts2rl.terminal_reward import GameResult


def seeds(rng: Random, count: int) -> list[str]:
    drawn = dict.fromkeys(rng.getrandbits(48) for _ in range(count))
    while len(drawn) < count:
        drawn[rng.getrandbits(48)] = None
    return [f"{seed:012X}" for seed in drawn]


def card_reward_metrics(groups: Sequence[GroupRollout], vocab: EntityVocabulary) -> dict:
    return reward_cards((episode for group in groups for episode in group.batch.episodes), vocab)


class _Cards:
    def __init__(self):
        self.offered = Counter()
        self.picked = Counter()
        self.alternatives = Counter()

    def add(self, episode, vocab):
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
            self.offered.update(set(cards.values()))
            choice = actions[step.action_index]
            if choice.kind == ActionKind.PICK_CARD_REWARD:
                self.picked[cards[step.action_index]] += 1
            else:
                self.alternatives[vocab.key_for(choice.content_id)] += 1

    def report(self):
        total_picked = self.picked.total()
        decisions = total_picked + self.alternatives.total()
        return {"decisions": decisions, "picked": total_picked, "pick_rate": total_picked / decisions if decisions else None,
                "alternatives": dict(sorted(self.alternatives.items())),
                "cards": {key: {"offered": count, "picked": self.picked[key], "pick_rate": self.picked[key] / count}
                          for key, count in sorted(self.offered.items())}}


def reward_cards(episodes: Iterable[EpisodeTrajectory], vocab: EntityVocabulary) -> dict:
    metrics = _Cards()
    for episode in episodes:
        metrics.add(episode, vocab)
    return metrics.report()


def floor_pass_rates(finals: Sequence[Obs | _Final]) -> dict:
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


class _Resources:
    def __init__(self):
        self.offered, self.chosen, self.forced = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        self.decisions, self.multi_option = Counter(), Counter()

    def add(self, episode, vocab):
        for step in episode.steps:
            obs = step.observation
            if (step.model != ModelRole.RESOURCE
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
            self.decisions[context] += 1
            self.multi_option[context] += len(keys) > 1
            self.offered[context].update(set(keys))
            self.chosen[context][choice] += 1
            if len(keys) == 1:
                self.forced[context][choice] += 1

    def report(self):
        return {context: {"decisions": self.decisions[context], "multi_option_decisions": self.multi_option[context],
                          "options": {key: {"offered": count, "chosen": self.chosen[context][key],
                                            "forced": self.forced[context][key], "choice_rate": self.chosen[context][key] / count}
                                      for key, count in sorted(options.items())}}
                for context, options in sorted(self.offered.items())}


def resource_choices(episodes: Iterable[EpisodeTrajectory], vocab: EntityVocabulary) -> dict:
    metrics = _Resources()
    for episode in episodes:
        metrics.add(episode, vocab)
    return metrics.report()


class _MapMetrics:
    def __init__(self):
        """Per adopted plan, using the same applicability masks as supervised training."""
        self.plans = self.paths = self.ancient = 0
        self.totals = [[0, 0., 0., 0.] for _ in HEADS]

    def add(self, episode):
        final = episode.final_observation
        for plan in episode.map_plans:
            self.plans += 1
            self.paths += plan.evaluated
            self.ancient += plan.state.ancient
            if plan.head is None:
                continue
            outcomes, valid = targets(plan.state.act, final.act, final.victory)
            for i, (label, active) in enumerate(zip(outcomes, valid)):
                if active:
                    p = plan.probabilities[i]
                    row = self.totals[i]
                    row[0] += 1
                    row[1] += p
                    row[2] += label
                    row[3] += (p - label) ** 2

    def report(self):
        heads = {name: {"count": n, "mean_probability": prob/n if n else None,
                        "positive_rate": pos/n if n else None, "brier": error/n if n else None}
                 for name, (n, prob, pos, error) in zip(HEADS, self.totals)}
        return {"decisions": self.plans, "ancient": self.ancient, "evaluated_paths": self.paths,
                "paths_per_decision": self.paths/self.plans if self.plans else None, "heads": heads}


def map_metrics(episodes: Sequence[EpisodeTrajectory]) -> dict:
    metrics = _MapMetrics()
    for episode in episodes:
        metrics.add(episode)
    return metrics.report()


class MapTrainingCurve:
    """Observe existing training losses. Never direct optimizer or sampling decisions."""

    interval = 100
    patience = 3
    min_delta = 1e-6  # Ignore round-off from differencing FP32 running totals.

    def __init__(self, *, episodes: int, output: Path, threshold: int, seed: int,
                 start_step: int, start_samples: int):
        self.output = output
        self.previous = [0.] * (2 * len(HEADS) + 2)
        self.report = dict(threshold=threshold, sampling_seed=seed, episodes=episodes,
                           start_optimizer_steps=start_step, start_cumulative_samples=start_samples,
                           interval=self.interval, patience=self.patience, min_delta=self.min_delta, status="observing",
                           saturation=None, best=None, points=[])

    def record(self, samples: int, updates: int, totals: list[float], *, final: bool):
        # Delta of train_map's accumulated sums, masked head counts and
        # sample-weighted batch loss. No extra forward or retained graph.
        delta = [v - prior for v, prior in zip(totals, self.previous, strict=True)]
        self.previous = totals
        report = self.report
        points = report["points"]
        size = samples - (points[-1]["samples"] if points else 0)
        loss = delta[-2] / size
        if not math.isfinite(loss):
            raise FloatingPointError("Map 训练损失不是有限值")
        counts = delta[len(HEADS):-2]
        losses = {h: delta[i] / n if n else None for i, (h, n) in enumerate(zip(HEADS, counts, strict=True))}
        point = dict(samples=samples, updates=updates, window_samples=size, loss=loss,
                     head_loss=losses, head_samples=dict(zip(HEADS, map(int, counts), strict=True)),
                     optimizer_steps=report["start_optimizer_steps"] + updates,
                     cumulative_samples=report["start_cumulative_samples"] + samples)
        points.append(point)
        # A short final window is reported but cannot trigger a plateau.
        if updates % self.interval == 0:
            best = report["best"]
            if best is None or loss < best["loss"] - self.min_delta:
                report["best"] = point
            elif report["saturation"] is None and updates - best["updates"] >= self.patience * self.interval:
                report["saturation"] = dict(onset=best, confirmed=point)
        if report["saturation"] is not None:
            report["status"] = "saturated"
        elif final:
            report["status"] = "not_reached"
        payload = json.dumps(report, indent=2, allow_nan=False).encode("utf-8")
        _atomic_write(self.output, lambda stream: stream.write(payload))
        print(f"Map training {updates} updates, {samples} samples, loss {loss:.6f}, {report['status']}",
              file=sys.stderr, flush=True)


@dataclass(frozen=True, slots=True)
class _Final:
    floor: int
    act: int
    victory: bool
    act2_combat_wins: int
    act2_boss_health_at_loss: tuple[int, int] | None


def evaluate(config: ExperimentConfig, collector: RoutedRolloutCollector, trainer: RoutedPPOTrainer,
             vocab: EntityVocabulary | None = None, *, plans: OfflinePlans | None = None) -> dict:
    return evaluate_policies(config, collector, trainer.policies, vocab, plans=plans)


def route_choices(episode, vocab, max_length):
    """Record physical moves and reachable options, excluding Ancient previews."""
    moves = []
    for plan in episode.map_plans:
        state = plan.state
        if state.ancient:
            continue
        rules = PlanningRules(state.topology, state.boss, bool(state.boots))
        options = rules.first(state.current, state.legal, state.boots, max_length)
        names = [vocab.key_for(rules.nodes[node].node_type_id) for node, _ in options]
        route = [vocab.key_for(t) for t in plan.path.node_type_ids]
        moves.append(dict(act=state.act, floor=state.floor, options=names, chosen=route[0], route=route))
    return moves


def evaluate_policies(config: ExperimentConfig, collector: RoutedRolloutCollector, policies: RolloutPolicies,
                      vocab: EntityVocabulary | None = None, *, plans: OfflinePlans | None = None,
                      record_routes: bool = False) -> dict:
    game, spec = config.game, config.evaluation
    # Draw independently of checkpoint RNGs, even when retrying a pending offline fit.
    sampling_seed = secrets.randbits(53) if plans is not None else spec.seed
    rng = Random(sampling_seed)
    ascension = game.ascension if spec.ascension is None else spec.ascension
    requests = [{"mode": "run", "character": game.character, "ascension": ascension,
                 "game_mode": game.mode, "seed": seed, "labels": vocab is not None} for seed in seeds(rng, spec.episodes)]
    policy_seeds = list(policy_sampling_seeds(spec.episodes, rng.getrandbits(32)))
    # Only retain scalar outcomes and aggregate counts after processing a game.
    finals = []
    cards, resources, mapping = _Cards(), _Resources(), _MapMetrics()
    details = [None] * len(requests)
    hp_limit = config.reward.max_act2_boss_remaining_hp_ratio
    incomplete = []
    discarded = []

    def consume(index: int, episode: EpisodeTrajectory):
        final = episode.final_observation
        finished = episode.termination == "game_over" and final is not None and final.done and not final.stuck
        if plans is not None and not finished:
            incomplete.append(index)
            discarded.append({"seed": requests[index]["seed"], "policy_seed": policy_seeds[index],
                              "termination": episode.termination, "error": episode.error})
            return
        health = final.act2_boss_health_at_loss if hp_limit is not None and final is not None else None
        if vocab is not None:
            cards.add(episode, vocab)
            resources.add(episode, vocab)
            details[index] = {"seed": requests[index]["seed"], "policy_seed": policy_seeds[index],
                              "termination": episode.termination, "error": episode.error,
                              "final_floor": final.floor if final is not None else None,
                              "act": final.act if final is not None else None,
                              "victory": final.victory if final is not None else None,
                              "act2_combat_wins": episode.act2_combat_wins,
                              "card_reward_pick_to_skip_probability": episode.card_reward_pick_to_skip_probability}
            if record_routes:
                details[index]["map_moves"] = route_choices(episode, vocab, config.models.map.path_max_length)
            if hp_limit is not None:
                details[index]["act2_boss_health_at_loss"] = health
        if not finished:
            return
        finals.append(_Final(final.floor, final.act, final.victory, episode.act2_combat_wins, health))
        mapping.add(episode)
        if plans is not None:
            plans.add_episode(episode, index)
            if len(finals) == 1 or len(finals) % 100 == 0:
                print(f"Map sampling {len(finals)}/{spec.episodes}, {len(plans)} plans", file=sys.stderr, flush=True)

    collector.collect(requests, policies, policy_seeds=policy_seeds, evaluation_sink=consume)
    profiles = [collector.profile]
    # Replace unfinished offline games only. Never discard a completed loss.
    if incomplete:
        games = {r["seed"] for r in requests}
        used = set(policy_seeds)
        for _ in range(3):
            indices, incomplete = sorted(incomplete), []
            for i in indices:
                while (game_seed := f"{rng.getrandbits(48):012X}") in games:
                    pass
                while (policy_seed := rng.getrandbits(32)) in used:
                    pass
                games.add(game_seed)
                used.add(policy_seed)
                requests[i]["seed"], policy_seeds[i] = game_seed, policy_seed
            collector.collect([requests[i] for i in indices], policies,
                              policy_seeds=[policy_seeds[i] for i in indices],
                              evaluation_sink=lambda j, ep: consume(indices[j], ep))
            profiles.append(collector.profile)
            if not incomplete:
                break
    if plans is not None:
        plans.order_by_seed()
    complete = len(finals) == spec.episodes
    result = {"versions": asdict(policies.versions), "sampling_seed": sampling_seed,
            "map_policy": "random" if collector.random_map else "mcts",
            "complete": len(finals), "requested": spec.episodes,
            "ascension": ascension, "win_rate": sum(obs.victory for obs in finals) / len(finals) if complete else None,
            "act1_clear_rate": sum(obs.act >= 1 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act3_reach_rate": sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act2_clear_rate": sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act2_three_win_rate": sum(episode.act2_combat_wins >= 3 for episode in finals) / len(finals)
            if complete else None,
            "floor_distribution": dict(Counter(obs.floor for obs in finals)),
            "floor_pass_rates": floor_pass_rates(finals),
            "interactions": sum(p.interactions for p in profiles),
            "map_value": mapping.report()}
    if discarded:
        result["incomplete_attempts"] = discarded
    if config.rollout.options(config.runtime.bf16).card_reward_skip_enabled:
        result.update(card_reward_picks_eligible_for_skip=sum(p.card_reward_picks_eligible_for_skip for p in profiles),
                      card_reward_forced_skips=sum(p.card_reward_forced_skips for p in profiles))
    if vocab is not None:
        result.update(card_rewards=cards.report(), resource_choices=resources.report(), episodes=details)
    if hp_limit is not None:
        health = [obs.act2_boss_health_at_loss for obs in finals]
        gated = [GameResult(obs.floor, obs.victory, act2_cleared=obs.act >= 2, act2_boss_health=boss)
                 for obs, boss in zip(finals, health, strict=True)]
        result.update(act2_boss_hp_gate_pass_rate=sum(row.reaches_act2_boss_hp_ratio(hp_limit) for row in gated) / len(finals)
                      if complete else None,
                      act2_boss_hp_losses_recorded=sum(boss is not None for boss in health))
    return result


@torch.inference_mode()
def combat_action_probabilities(model: CombatModel, frames: Sequence[Obs],
                                paths: Sequence[tuple[int, ...]] | None = None) -> list[list[float]]:
    """Score matched combat frames without sampling. Combat practice has no map path."""
    from sts2rl.entity_models import collate_entity_observations

    if model.training:
        raise ValueError("Use an evaluation-mode combat model")
    batch = collate_entity_observations(frames, device=next(model.parameters()).device, paths=paths)
    logits, _ = model.score(batch)
    probabilities = logits.float().softmax(-1).cpu()
    return [row[:frame.num_actions].tolist() for row, frame in zip(probabilities, frames, strict=True)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Three-policy checkpoint to evaluate")
    parser.add_argument("--output", type=Path, required=True, help="Path for the JSON evaluation report")
    parser.add_argument("--episodes", type=int, help="Override the evaluation episode count")
    parser.add_argument("--seed", type=int, help="Override the evaluation seed")
    parser.add_argument("--ascension", type=int, help="Override the evaluation ascension")
    parser.add_argument("--record-routes", action="store_true", help="Include planned routes and legal options for each map move")
    parser.add_argument("--map-search-budget", type=int, help="Override the maximum paths per Map decision for this evaluation")
    parser.add_argument("--envs", type=int, help="Override the number of parallel game environments")
    parser.add_argument("--threads", type=int, help="Override the number of PyTorch threads")
    parser.add_argument("--device", help="Run all three policies on this device, for example cpu or cuda:0")
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("--output must differ from --checkpoint")

    state = read_experiment(args.checkpoint)
    config = ExperimentConfig.from_dict(state["experiment_config"])
    spec = {name: getattr(args, name) for name in ("episodes", "seed", "ascension") if getattr(args, name) is not None}
    try:
        if args.map_search_budget is not None:
            planner = replace(config.models.map, search_budget=args.map_search_budget)
            config = replace(config, models=replace(config.models, map=planner))
        config = replace(config, evaluation=replace(config.evaluation, **spec),
                         rollout=replace(config.rollout, envs=args.envs) if args.envs is not None else config.rollout,
                         runtime=replace(config.runtime, threads=args.threads)
                         if args.threads is not None else config.runtime)
    except ValueError as error:
        parser.error(str(error))

    device = args.device or config.runtime.device
    map_device = args.device or config.runtime.map_rollout_device or device
    map_cuda_graphs = config.runtime.map_cuda_graphs and torch.device(map_device).type == "cuda"
    torch.set_num_threads(config.runtime.threads)
    with VecEnv(min(config.rollout.envs, config.evaluation.episodes),
                labels=True, compact=config.rollout.compact_observations) as env:
        vocab = env.envs[0].entity_vocabulary()
        vocabulary_hash = hashlib.sha256("\n".join(vocab.keys).encode("utf-8")).hexdigest()
        if vocabulary_hash != state["vocabulary_hash"]:
            parser.error("Checkpoint vocabulary does not match the game engine")
        models = (CombatModel(config.models.combat), ResourceModel(config.models.resource),
                  MapPolicyModel(vocab, config.models.map))
        for role, model in zip(ModelRole, models, strict=True):
            model.load_state_dict(state["models"][role.value])
        policies = RolloutPolicies(*models, PolicyVersions(**state["versions"]), device=device,
                                   map_device=map_device, map_cuda_graphs=map_cuda_graphs)
        collector = RoutedRolloutCollector(env, config.rollout.options(config.runtime.bf16))
        started = perf_counter()
        report = evaluate_policies(config, collector, policies, vocab, record_routes=args.record_routes)
        report.update(elapsed_seconds=perf_counter() - started, map_search_budget=config.models.map.search_budget,
                      map_objective=config.models.map.objective)
    report.update(training_interactions=state["environment_interactions"], iteration=state["training_step"])
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write(args.output, lambda stream: stream.write(payload.encode("utf-8")))
    print(f"{args.output} ({report['complete']}/{report['requested']} games completed)")
    return 0 if report["complete"] == report["requested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

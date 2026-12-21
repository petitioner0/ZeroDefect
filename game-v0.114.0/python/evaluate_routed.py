"""Evaluate a dual-policy checkpoint and report routed evaluation metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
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


@dataclass(frozen=True, slots=True)
class _Final:
    floor: int
    act: int
    victory: bool
    act2_combat_wins: int
    act2_boss_health_at_loss: tuple[int, int] | None


def evaluate(config: ExperimentConfig, collector: RoutedRolloutCollector, trainer: RoutedPPOTrainer,
             vocab: EntityVocabulary | None = None) -> dict:
    return evaluate_policies(config, collector, trainer.policies, vocab)


def evaluate_policies(config: ExperimentConfig, collector: RoutedRolloutCollector, policies: RolloutPolicies,
                      vocab: EntityVocabulary | None = None) -> dict:
    game, spec = config.game, config.evaluation
    sampling_seed = spec.seed
    rng = Random(sampling_seed)
    ascension = game.ascension if spec.ascension is None else spec.ascension
    requests = [{"mode": "run", "character": game.character, "ascension": ascension,
                 "game_mode": game.mode, "seed": seed, "labels": vocab is not None} for seed in seeds(rng, spec.episodes)]
    policy_seeds = list(policy_sampling_seeds(spec.episodes, rng.getrandbits(32)))
    # Only retain scalar outcomes and aggregate counts after processing a game.
    finals = []
    cards, resources = _Cards(), _Resources()
    details = [None] * len(requests)
    hp_limit = config.reward.max_act2_boss_remaining_hp_ratio

    def consume(index: int, episode: EpisodeTrajectory):
        final = episode.final_observation
        finished = episode.termination == "game_over" and final is not None and final.done and not final.stuck
        health = final.act2_boss_health_at_loss if final is not None else None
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
            if health is not None or hp_limit is not None:
                details[index]["act2_boss_health_at_loss"] = health
        if not finished:
            return
        finals.append(_Final(final.floor, final.act, final.victory, episode.act2_combat_wins, health))
    collector.collect(requests, policies, policy_seeds=policy_seeds, evaluation_sink=consume)
    complete = len(finals) == spec.episodes
    result = {"versions": asdict(policies.versions), "sampling_seed": sampling_seed,
            "complete": len(finals), "requested": spec.episodes,
            "ascension": ascension, "win_rate": sum(obs.victory for obs in finals) / len(finals) if complete else None,
            "act1_clear_rate": sum(obs.act >= 1 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act3_reach_rate": sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act2_clear_rate": sum(obs.act >= 2 or obs.victory for obs in finals) / len(finals) if complete else None,
            "act2_three_win_rate": sum(episode.act2_combat_wins >= 3 for episode in finals) / len(finals)
            if complete else None,
            "floor_distribution": dict(Counter(obs.floor for obs in finals)),
            "floor_pass_rates": floor_pass_rates(finals),
            "interactions": collector.profile.interactions}
    if config.rollout.options(config.runtime.bf16).card_reward_skip_enabled:
        result.update(card_reward_picks_eligible_for_skip=collector.profile.card_reward_picks_eligible_for_skip,
                      card_reward_forced_skips=collector.profile.card_reward_forced_skips)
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
def combat_action_probabilities(model: CombatModel, frames: Sequence[Obs]) -> list[list[float]]:
    """Score matched combat frames without sampling."""
    from sts2rl.entity_models import collate_entity_observations

    if model.training:
        raise ValueError("Use an evaluation-mode combat model")
    batch = collate_entity_observations(frames, device=next(model.parameters()).device)
    logits, _ = model.score(batch)
    probabilities = logits.float().softmax(-1).cpu()
    return [row[:frame.num_actions].tolist() for row, frame in zip(probabilities, frames, strict=True)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Dual-model checkpoint to evaluate")
    parser.add_argument("--output", type=Path, required=True, help="Path for the JSON evaluation report")
    parser.add_argument("--episodes", type=int, help="Override the evaluation episode count")
    parser.add_argument("--seed", type=int, help="Override the evaluation seed")
    parser.add_argument("--ascension", type=int, help="Override the evaluation ascension")
    parser.add_argument("--envs", type=int, help="Override the number of parallel game environments")
    parser.add_argument("--threads", type=int, help="Override the number of PyTorch threads")
    parser.add_argument("--device", help="Run both policies on this device, for example cpu or cuda:0")
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("--output must differ from --checkpoint")

    state = read_experiment(args.checkpoint)
    config = ExperimentConfig.from_dict(state["experiment_config"])
    spec = {name: getattr(args, name) for name in ("episodes", "seed", "ascension") if getattr(args, name) is not None}
    try:
        config = replace(config, evaluation=replace(config.evaluation, **spec),
                         rollout=replace(config.rollout, envs=args.envs) if args.envs is not None else config.rollout,
                         runtime=replace(config.runtime, threads=args.threads)
                         if args.threads is not None else config.runtime)
    except ValueError as error:
        parser.error(str(error))

    device = args.device or config.runtime.device
    torch.set_num_threads(config.runtime.threads)
    with VecEnv(min(config.rollout.envs, config.evaluation.episodes),
                labels=True, compact=config.rollout.compact_observations) as env:
        vocab = env.envs[0].entity_vocabulary()
        vocabulary_hash = hashlib.sha256("\n".join(vocab.keys).encode("utf-8")).hexdigest()
        if vocabulary_hash != state["vocabulary_hash"]:
            parser.error("Checkpoint vocabulary does not match the game engine")
        models = (CombatModel(config.models.combat), ResourceModel(config.models.resource))
        for role, model in zip(ModelRole, models, strict=True):
            model.load_state_dict(state["models"][role.value])
        policies = RolloutPolicies(*models, PolicyVersions(**state["versions"]), device=device)
        collector = RoutedRolloutCollector(env, config.rollout.options(config.runtime.bf16))
        started = perf_counter()
        report = evaluate_policies(config, collector, policies, vocab)
        report.update(elapsed_seconds=perf_counter() - started)
    report.update(training_interactions=state["environment_interactions"], iteration=state["training_step"])
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write(args.output, lambda stream: stream.write(payload.encode("utf-8")))
    print(f"{args.output} ({report['complete']}/{report['requested']} games completed)")
    return 0 if report["complete"] == report["requested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

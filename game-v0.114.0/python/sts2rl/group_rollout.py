"""Collect full same-seed groups on a single frozen cohort of routed policies."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Sequence
from uuid import uuid4

from sts2env import VecEnv

from .routed_rollout import RolloutBatch, RolloutOptions, RolloutPolicies, RolloutProfile, RoutedRolloutCollector, policy_sampling_seeds
from .terminal_reward import GameResult, TerminalRewardConfig, terminal_rewards


@dataclass(frozen=True)
class GroupRollout:
    group_id: str
    game_seed: str
    policy_seeds: tuple[int, ...]  # aligned with batch.episodes
    batch: RolloutBatch


class GroupRolloutCollector:
    def __init__(self, env: VecEnv, *, k: int = 16, reward_config: TerminalRewardConfig = TerminalRewardConfig(),
                 options: RolloutOptions = RolloutOptions(), game_mode: str = "standard") -> None:
        if k < 2:
            raise ValueError("Group 的 K 必须至少为 2")
        self._collector = RoutedRolloutCollector(env, options)
        self.k = k
        self.reward_config = reward_config
        self.game_mode = game_mode

    @property
    def profile(self) -> RolloutProfile:
        return self._collector.profile

    def collect(self, policies: RolloutPolicies, *, character: str, ascension: int, game_seed: str,
                policy_seed: int | None = None, observed_win_rate: float | None = None) -> GroupRollout:
        return self.collect_many(policies, character=character, ascension=ascension, game_seeds=(game_seed,),
                                 policy_seed=policy_seed, observed_win_rate=observed_win_rate)[0]

    def collect_many(self, policies: RolloutPolicies, *, character: str, ascension: int,
                     game_seeds: Sequence[str], policy_seed: int | None = None,
                     observed_win_rate: float | None = None) -> tuple[GroupRollout, ...]:
        """Share engine slots across groups, then rank each group's complete cohort."""
        if not game_seeds:
            raise ValueError("至少需要一个 Group")
        seeds = policy_sampling_seeds(self.k * len(game_seeds), policy_seed)
        requests = [{"mode": "run", "character": character, "ascension": ascension,
                     "seed": seed, "game_mode": self.game_mode} for seed in game_seeds for _ in range(self.k)]
        group_probabilities = [self._collector.options.draw_card_reward_skip_probability(seed) for seed in seeds[::self.k]]
        rollout = self._collector.collect(requests, policies, policy_seeds=seeds,
                                          card_reward_skip_probabilities=[p for p in group_probabilities for _ in range(self.k)])
        groups = []
        for start, seed in enumerate(game_seeds):
            group_id = uuid4().hex
            rows = slice(start * self.k, (start + 1) * self.k)
            episodes = rollout.episodes[rows]
            results = []
            for episode in episodes:
                final = episode.final_observation
                if episode.termination != "game_over" or final is None or not final.done or final.stuck:
                    detail = episode.error or episode.termination
                    raise RuntimeError(f"Group {group_id} 的轨迹 {episode.episode_id} 缺少真实终局：{detail}")
                results.append(GameResult(final.floor, final.victory, episode.act2_combat_wins,
                                          act1_cleared=final.act >= 1 or final.victory,
                                          act2_cleared=final.act >= 2 or final.victory,
                                          act2_boss_health=final.act2_boss_health_at_loss))
            if len(results) != self.k:
                raise RuntimeError(f"Group {group_id} 缺少真实终局")
            rewards = terminal_rewards(results, policies.versions, config=self.reward_config, observed_win_rate=observed_win_rate)
            rewarded = []
            for episode, reward in zip(episodes, rewards):
                last = episode.steps[-1]
                rewarded.append(replace(episode, terminal_reward=reward,
                                        steps=(*episode.steps[:-1], replace(last, reward=reward.final_reward))))
            batch = RolloutBatch(policies.versions, tuple(rewarded))
            groups.append(GroupRollout(group_id, seed, seeds[rows], batch))
        return tuple(groups)

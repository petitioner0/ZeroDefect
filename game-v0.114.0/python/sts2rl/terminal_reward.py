"""Reward complete games using only their group and their true terminal results."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .routed_rollout import PolicyVersions


@dataclass(frozen=True)
class GameResult:
    final_floor: int
    win: bool
    act2_combat_wins: int = 0
    act1_cleared: bool = False
    act2_cleared: bool = False
    act2_boss_health: tuple[int, int] | None = None

    @property
    def rank_key(self) -> tuple[bool, int]:
        return self.win, 0 if self.win else self.final_floor

    @property
    def act2_boss_hp_ratio(self) -> Fraction | None:
        if self.win or self.act2_boss_health is None:
            return None
        remaining, starting_max = self.act2_boss_health
        return Fraction(remaining, starting_max) if starting_max > 0 else None

    def reaches_act2_boss_hp_ratio(self, limit: float) -> bool:
        if self.act2_cleared or self.win:
            return True
        if self.act2_boss_health is None:
            return False
        remaining, starting_max = self.act2_boss_health
        return remaining <= limit * starting_max


@dataclass(frozen=True)
class TerminalReward:
    result: GameResult
    group_results: tuple[GameResult, ...]
    rank_reward: float
    win_reward: float
    alpha: float
    final_reward: float
    policy_versions: PolicyVersions
    group_rank: int | None = None


@dataclass(frozen=True)
class TerminalRewardConfig:
    """Alpha is the weight of the binary reward on a loss."""

    alpha: float = 0.0
    binary_win_rate_threshold: float | None = None
    min_act2_combat_wins: int = 0
    require_act1_clear: bool = False
    require_act2_clear: bool = False
    max_act2_boss_remaining_hp_ratio: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha 必须在 [0, 1] 内")
        if self.binary_win_rate_threshold is not None and not 0 <= self.binary_win_rate_threshold <= 1:
            raise ValueError("胜率阈值必须在 [0, 1] 内")
        if type(self.min_act2_combat_wins) is not int or self.min_act2_combat_wins < 0:
            raise ValueError("第二幕最低战斗胜场数必须为非负整数")
        limit = self.max_act2_boss_remaining_hp_ratio
        if limit is not None and not 0 <= limit <= 1:
            raise ValueError("第二幕 Boss 的剩余生命比例门槛必须在 [0, 1] 内")

    def effective_alpha(self, observed_win_rate: float | None = None) -> float:
        threshold = self.binary_win_rate_threshold
        if observed_win_rate is not None:
            if not 0 <= observed_win_rate <= 1:
                raise ValueError("实测终局胜率必须在 [0, 1] 内")
            if threshold is not None and observed_win_rate > threshold:
                return 1.0
        return self.alpha

    def gate(self) -> dict[str, bool | int | float]:
        gate = {"require_act1_clear": self.require_act1_clear, "min_act2_combat_wins": self.min_act2_combat_wins,
                "require_act2_clear": self.require_act2_clear}
        if self.max_act2_boss_remaining_hp_ratio is not None:
            gate["max_act2_boss_remaining_hp_ratio"] = self.max_act2_boss_remaining_hp_ratio
        return gate


def terminal_rewards(results: Sequence[GameResult], policy_versions: PolicyVersions, *,
                     config: TerminalRewardConfig = TerminalRewardConfig(),
                     observed_win_rate: float | None = None) -> tuple[TerminalReward, ...]:
    """Return rewards in input order; ties contribute zero to the pairwise ranking."""
    group = tuple(results)
    size = len(group)
    if size < 2:
        raise ValueError("组内排名至少需要两条完整轨迹")
    alpha = config.effective_alpha(observed_win_rate)
    hp_limit = config.max_act2_boss_remaining_hp_ratio
    counts = Counter(result.rank_key for result in group)
    ranks = {}
    below = 0
    for key, tied in sorted(counts.items()):
        above = size - below - tied
        ranks[key] = below, above
        below += tied

    boss_ratios = [result.act2_boss_hp_ratio if hp_limit is not None else None for result in group]
    ratios_by_floor = defaultdict(list)
    for result, ratio in zip(group, boss_ratios, strict=True):
        if ratio is not None:
            ratios_by_floor[result.final_floor].append(ratio)
    for ratios in ratios_by_floor.values():
        ratios.sort()

    rewards = []
    for result, ratio in zip(group, boss_ratios, strict=True):
        below, above = ranks[result.rank_key]
        if ratio is not None:
            ratios = ratios_by_floor[result.final_floor]
            # Compare only recorded Boss losses on this floor. Lower remaining HP ranks higher.
            below += len(ratios) - bisect_right(ratios, ratio)
            above += bisect_left(ratios, ratio)
        rank = (below - above) / (size - 1)
        outcome = 1.0 if result.win else -1.0
        final = 1.0 if result.win else (1 - alpha) * rank + alpha * outcome
        missed_act1_gate = config.require_act1_clear and not (result.act1_cleared or result.win)
        missed_act2_gate = config.require_act2_clear and not (result.act2_cleared or result.win)
        missed_boss_hp_gate = hp_limit is not None and not result.reaches_act2_boss_hp_ratio(hp_limit)
        if missed_act1_gate or missed_act2_gate or missed_boss_hp_gate or result.act2_combat_wins < config.min_act2_combat_wins:
            final = -1.0
        rewards.append(TerminalReward(result, group, rank, outcome, alpha, final, policy_versions, group_rank=above + 1))
    return tuple(rewards)

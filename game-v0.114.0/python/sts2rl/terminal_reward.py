"""Reward complete games using only their group and their true terminal results."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .routed_rollout import PolicyVersions


@dataclass(frozen=True)
class GameResult:
    final_floor: int
    win: bool
    act2_combat_wins: int = 0

    @property
    def rank_key(self) -> tuple[bool, int]:
        return self.win, 0 if self.win else self.final_floor


@dataclass(frozen=True)
class TerminalReward:
    result: GameResult
    group_results: tuple[GameResult, ...]
    rank_reward: float
    win_reward: float
    alpha: float
    final_reward: float
    policy_versions: PolicyVersions


@dataclass(frozen=True)
class TerminalRewardConfig:
    """Alpha is the weight of the binary reward on a loss."""

    alpha: float = 0.0
    binary_win_rate_threshold: float | None = None
    min_act2_combat_wins: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha 必须在 [0, 1] 内")
        if self.binary_win_rate_threshold is not None and not 0 <= self.binary_win_rate_threshold <= 1:
            raise ValueError("胜率阈值必须在 [0, 1] 内")
        if type(self.min_act2_combat_wins) is not int or self.min_act2_combat_wins < 0:
            raise ValueError("第二幕最低战斗胜场数必须为非负整数")

    def effective_alpha(self, observed_win_rate: float | None = None) -> float:
        threshold = self.binary_win_rate_threshold
        if observed_win_rate is not None:
            if not 0 <= observed_win_rate <= 1:
                raise ValueError("实测终局胜率必须在 [0, 1] 内")
            if threshold is not None and observed_win_rate > threshold:
                return 1.0
        return self.alpha


def terminal_rewards(results: Sequence[GameResult], policy_versions: PolicyVersions, *,
                     config: TerminalRewardConfig = TerminalRewardConfig(),
                     observed_win_rate: float | None = None) -> tuple[TerminalReward, ...]:
    """Return rewards in input order; ties contribute zero to the pairwise ranking."""
    group = tuple(results)
    size = len(group)
    if size < 2:
        raise ValueError("组内排名至少需要两条完整轨迹")
    alpha = config.effective_alpha(observed_win_rate)
    counts = Counter(result.rank_key for result in group)
    ranks = {}
    below = 0
    for key, tied in sorted(counts.items()):
        above = size - below - tied
        ranks[key] = (below - above) / (size - 1)
        below += tied

    rewards = []
    for result in group:
        rank = ranks[result.rank_key]
        outcome = 1.0 if result.win else -1.0
        final = 1.0 if result.win else (1 - alpha) * rank + alpha * outcome
        if result.act2_combat_wins < config.min_act2_combat_wins:
            final = -1.0
        rewards.append(TerminalReward(result, group, rank, outcome, alpha, final, policy_versions))
    return tuple(rewards)

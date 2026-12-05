"""Resolve ownership of a whole engine decision before any policy scores it."""
from enum import StrEnum

import numpy as np

from sts2env import ActionKind, DecisionKind, Obs


class ModelRole(StrEnum):
    COMBAT = "combat"
    RESOURCE = "resource"
    MAP = "map"


_RESOURCE_DECISIONS = frozenset({
    DecisionKind.CARD_REWARD, DecisionKind.BUNDLE, DecisionKind.REWARDS,
    DecisionKind.EVENT, DecisionKind.REST_SITE, DecisionKind.SHOP,
    DecisionKind.TREASURE, DecisionKind.MINIGAME,
})


def route_decision(obs: Obs) -> ModelRole | None:
    """Return the only policy allowed to act, or None for a terminal frame."""
    if obs.done or obs.stuck:
        return None
    obs._require_public()
    kind = obs.decision
    if obs.num_actions == 0:
        raise ValueError(f"{kind.name} 缺少合法动作")

    map_rows = obs.cand_ints[:, 0] == ActionKind.MAP_MOVE
    if kind == DecisionKind.MAP:
        if not np.all(map_rows):
            raise ValueError("地图策略需要 map_moves_only")
        return ModelRole.MAP
    if np.any(map_rows):
        raise ValueError(f"{kind.name} 包含地图移动候选")

    if kind == DecisionKind.COMBAT or (kind == DecisionKind.CARD_SELECT and obs.in_combat):
        return ModelRole.COMBAT
    if kind == DecisionKind.CARD_SELECT or kind in _RESOURCE_DECISIONS:
        return ModelRole.RESOURCE
    raise ValueError(f"未分配决策类型 {kind.name}")

"""杀戮尖塔2 无头引擎的 Python 接口。

Sts2Env：单个引擎进程；VecEnv：多个进程并行。观测格式见 protocol.py 和 docs/architecture.md。
"""
from .protocol import Obs, DecisionKind, ActionKind, TokenKind, Zone
from .observation import (ActionCandidate, CombatObservation, ContentId, EntityObservation, EntityVocabulary,
                          InstanceId, MapNode, MapObservation, MapPathCandidate, MapPathStats, NodeId,
                          ResourceObservation)
from .env import Sts2Env, VecEnv, EngineError

__all__ = [
    "Obs", "DecisionKind", "ActionKind", "TokenKind", "Zone", "Sts2Env", "VecEnv", "EngineError",
    "ActionCandidate", "CombatObservation", "ContentId", "EntityObservation", "EntityVocabulary",
    "InstanceId", "MapNode", "MapObservation", "MapPathCandidate", "MapPathStats", "NodeId", "ResourceObservation",
]

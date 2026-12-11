"""观测帧的解析。布局与 engine/Sts2Headless/Engine/Observation.cs 一致，改动时两边同时改 FORMAT_VERSION。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .observation import ActionCandidate, CombatObservation, EntityObservation, MapObservation, ResourceObservation

FIRST_PUBLIC_FORMAT = 30
FORMAT_MAP_PATHS = 31
FORMAT_VERSION = 32
# 历史帧只用于诊断。各格式的列宽保留在下方，公开观测见 docs/observation-schema.md。
COMPAT_VERSIONS = range(12, FORMAT_VERSION + 1)
FORMAT_REGENT = 20
FORMAT_SILENT = 21
FORMAT_IRON_NECRO = 22
FORMAT_SILENT2 = 23
FORMAT_FOOL = 24
FORMAT_FOOL2 = 25
FORMAT_FOOL3 = 26
FORMAT_FOOL4 = 27
FORMAT_IRON2 = 28
FORMAT_ALL = 29
def format_for(character: str) -> int:
    """六个角色使用相同的当前格式。"""
    return FORMAT_VERSION
HEADER_INTS = 34
HEADER_INTS_V18 = 32     # 版本 18 的头部长度（版本 19 加了 32、33：留到下回合的手牌张数、下回合实际能进手的张数，决策记录 227）
HEADER_INTS_V17 = 30     # 版本 17 的头部长度（版本 18 加了 30、31：还没领的卡牌奖励个数、下回合名义抽牌张数，决策记录 210）
HEADER_INTS_V16 = 28     # 版本 16 的头部长度（版本 17 加了 28、29：商店删牌次数、下一次删牌价格，决策记录 209）
HEADER_INTS_V15 = 26     # 版本 15 的头部长度（版本 16 加了 26、27：出牌途中能否抽牌、手牌空位，决策记录 204）
HEADER_INTS_V14 = 24     # 版本 14 的头部长度（版本 15 加了 24、25：本幕已打赢、还要打的 Boss 数）
HEADER_INTS_V13 = 18     # 版本 13 及以前的头部长度；解析时补 0 到 HEADER_INTS
TOK_INTS, TOK_FEATS, TOK_PRIV = 5, 30, 2
TOK_FEATS_V28 = 22      # 版本 27、28 每条记录 22 个特征（版本 29 加了 22–29）
TOK_FEATS_V26 = 20      # 版本 26 及以前每条记录 20 个特征（版本 27 加了 20、21：手牌的标黄、标红）


def tok_feats_n(ver: int) -> int:
    """这个版本的帧里每条记录有几个特征（解析原始字节的工具用；parse 之后一律补到 TOK_FEATS）。"""
    return TOK_FEATS if ver >= 29 else TOK_FEATS_V28 if ver >= 27 else TOK_FEATS_V26
CAND_INTS, CAND_FEATS = 5, 20
PUBLIC_CAND_FEATS = 3
CAND_FEATS_V28 = 14     # 版本 26–28 每个候选 14 个特征（版本 29 加了 14–19）
CAND_FEATS_V25 = 12     # 版本 19–25 每个候选 12 个特征（版本 26 加了 12、13：这一步当场得到的能量、之后进手的牌数）
CAND_FEATS_V18 = 8      # 版本 18 及以前每个候选 8 个特征（版本 19 加了 8–11：当场格挡、冰霜被动变化、做完这一步结束回合的预计掉血、剩余生命）


class DecisionKind(IntEnum):
    STUCK = 0
    COMBAT = 1
    CARD_SELECT = 2
    CARD_REWARD = 3
    BUNDLE = 4
    REWARDS = 5
    EVENT = 6
    REST_SITE = 7
    SHOP = 8
    TREASURE = 9
    MINIGAME = 10
    MAP = 11
    GAME_OVER = 12


class ActionKind(IntEnum):
    NONE = 0
    END_TURN = 1
    PLAY_CARD = 2
    USE_POTION = 3
    DISCARD_POTION = 4
    SELECT_CARD = 5
    CONFIRM_SELECTION = 6
    PICK_CARD_REWARD = 7
    CARD_REWARD_ALT = 8
    PICK_BUNDLE = 9
    TAKE_REWARD = 10
    LEAVE = 11
    EVENT_OPTION = 12
    REST_OPTION = 13
    BUY = 14
    MAP_MOVE = 15
    PICK_RELIC = 16
    SKIP_RELIC = 17
    MINIGAME_CELL = 18


class TokenKind(IntEnum):
    PAD = 0
    GLOBAL = 1
    CREATURE = 2
    POWER = 3
    CARD = 4
    RELIC = 5
    POTION = 6
    ORB = 7
    MAP_NODE = 8
    OPTION = 9
    MOVE = 10       # 怪物招式预告（格式版本 3 起），所属记录为怪物
    SPHERE_CELL = 11  # Crystal Sphere 已揭开的格子（格式版本 4 起），只在小游戏决策里出现
    SELECT_PROMPT = 12  # 选牌说明（格式版本 5 起），只在选牌决策里出现
    SELECTED_CARD = 13  # 选牌界面里已选中的牌（格式版本 5 起）
    ROUTE_SUMMARY = 14  # 路线摘要（格式版本 7 起）：地图决策时每个现在可前往的节点一条，reset 带 route_summary 时才有
    COMBAT_STAT = 15    # 战斗计数（格式版本 11 起）：玩家的本回合、本场计数，多形态怪物的形态；所属记录为对应生物
    ENCOUNTER_POOL = 16  # 出怪池（格式版本 15 起）：本幕各池的每种遭遇，打过几次、还在不在袋里、下一场是它的概率；只加到全局记录上
    FUTURE_CONTENT = 17  # 整局预生成内容（决策记录 259，格式版本不变）：reset 带 privileged 与 future_content 时，整局模式战斗外的帧才有；特权，只进价值头
    ORACLE = 20     # 预知记录（决策记录 280，格式版本不变）：reset 带 privileged 与 oracle 时，整局模式战斗外的帧才有——近期卡牌奖励、药水、精英遗物、遗物袋、问号房的推算结果；特权，只进价值头


    EVENT_PARAMETER = 21


class Zone(IntEnum):
    NONE = 0
    ALLY = 1
    ENEMY = 2
    HAND = 3
    DRAW = 4
    DISCARD = 5
    EXHAUST = 6
    DECK = 7
    OFFER = 8
    PLAY = 9
    PACK1 = 10      # 卡包界面第 1 包的牌（格式版本 6 起）
    PACK2 = 11      # 卡包界面第 2 包的牌
    UPGRADE_PREVIEW = 12    # 升级类选牌里某张牌升级后的样子（格式版本 9 起；候选的对象 B）
    REWARD_GROUP1 = 13      # 这一组奖励里第 1 个卡牌奖励的选项记录与它的牌（格式版本 18 起）
    REWARD_GROUP2 = 14      # 第 2 个
    REWARD_GROUP3 = 15      # 第 3 个及以后
    DRAW_TOP1 = 16          # 格式 20：玩家知道位置的抽牌堆第 1 张（被放到顶部、还没抽走或洗掉；不进抽牌堆的汇总，作为核心记录）
    DRAW_TOP2 = 17          # 第 2 张
    DRAW_TOP3 = 18          # 第 3 张及以后


@dataclass(frozen=True)
class MapPathData:
    lengths: np.ndarray
    node_type_ids: np.ndarray  # [路径候选数, 配置上限]，0 是填充
    representative_node_ids: tuple[tuple[int, ...], ...] | np.ndarray
    raw_count: int
    elapsed_microseconds: int
    free_travel_uses: int
    path_width: int | None = None

    @property
    def model_types(self) -> np.ndarray:
        return self.node_type_ids[:, :int(self.lengths.max(initial=0))]

    @property
    def next_node_ids(self) -> tuple[int, ...]:
        if isinstance(self.representative_node_ids, np.ndarray):
            return tuple(self.representative_node_ids[:, 0].tolist())
        return tuple(int(path[0]) for path in self.representative_node_ids)

    @property
    def max_length(self) -> int:
        return self.path_width or self.node_type_ids.shape[1]


@dataclass
class Obs:
    """一个决策点的观测。公开格式的 tok_priv 全零，用于兼容批次布局。"""
    header: np.ndarray            # int32[34]
    tok_ints: np.ndarray          # int32[n, 5]：类型、词表 ID、区域、所属记录、附加 ID
    tok_feats: np.ndarray         # float32[n, TOK_FEATS]（版本 27 以前的帧 20–21 补 0）
    tok_priv: np.ndarray          # float32[n, 2]
    cand_ints: np.ndarray         # int32[m, 5]：动作类型、记录 A、记录 B、词表 ID、保留
    cand_feats: np.ndarray        # float32[m, CAND_FEATS]
    labels: list[str] = field(default_factory=list)
    extra: dict | None = None     # 整局 reset 带 snapshots 时：选路线帧有 "snapshot"（玩家快照 JSON 文本），战斗开始帧有 "combat"
    map_paths: MapPathData | None = None
    wire_bytes: int = 0
    map_boss_node_id: int | None = None
    map_free_travel_uses: int = 0

    @property
    def format_version(self) -> int: return int(self.header[0])
    @property
    def decision(self) -> DecisionKind: return DecisionKind(int(self.header[1]))
    @property
    def num_actions(self) -> int: return int(self.header[3])
    @property
    def done(self) -> bool: return bool(self.header[4])
    @property
    def victory(self) -> bool: return bool(self.header[5])
    @property
    def act(self) -> int: return int(self.header[6])
    @property
    def floor(self) -> int: return int(self.header[7])
    @property
    def hp(self) -> int: return int(self.header[8])
    @property
    def max_hp(self) -> int: return int(self.header[9])
    @property
    def gold(self) -> int: return int(self.header[10])
    @property
    def in_combat(self) -> bool: return bool(self.header[11])
    @property
    def combats_won(self) -> int: return int(self.header[12])
    @property
    def steps(self) -> int: return int(self.header[13])
    @property
    def stuck(self) -> bool: return bool(self.header[15])
    @property
    def ancient_relic_offer(self) -> bool:
        return self.map_boss_node_id is not None and self.decision == DecisionKind.EVENT

    @property
    def bosses(self) -> tuple[int, int]:
        """本幕 Boss 与第二个 Boss 的词表 ID（没有为 0）；战斗模式只在打 Boss 时有。"""
        return int(self.header[16]), int(self.header[17])

    @property
    def act2_boss_health_at_loss(self) -> tuple[int, int] | None:
        """Remaining and opening maximum HP on terminal Act 2 Boss losses, when recorded."""
        if self.format_version < 32 or not self.done or self.victory or self.act != 1:
            return None
        remaining, maximum = self.tok_feats[0, 17:19]
        return (int(remaining), int(maximum)) if maximum > 0 else None

    @property
    def combat(self) -> CombatObservation | None:
        from .observation import CombatObservation
        self._require_public()
        return CombatObservation.from_obs(self) if self.in_combat else None

    @property
    def resources(self) -> ResourceObservation:
        from .observation import ResourceObservation
        self._require_public()
        return ResourceObservation.from_obs(self)

    @property
    def map(self) -> MapObservation:
        from .observation import MapObservation
        self._require_public()
        return MapObservation.from_obs(self)

    @property
    def actions(self) -> tuple[ActionCandidate, ...]:
        from .observation import ActionCandidate
        self._require_public()
        return tuple(ActionCandidate.from_obs(self, i) for i in range(self.num_actions))

    def entity(self, instance_id: int) -> EntityObservation:
        from .observation import EntityObservation
        return EntityObservation.from_obs(self, instance_id)

    def _require_public(self) -> None:
        if not FIRST_PUBLIC_FORMAT <= self.format_version <= FORMAT_VERSION:
            raise ValueError(f"公开观测接口需要格式 {FIRST_PUBLIC_FORMAT}–{FORMAT_VERSION}，收到 {self.format_version}")


def parse(buf: bytes, *, compact: bool = False) -> Obs:
    ver = int(np.frombuffer(buf, dtype=np.int32, count=1)[0])
    if ver not in COMPAT_VERSIONS:
        raise ValueError(f"观测格式版本不符：引擎 {ver}，Python {FORMAT_VERSION}")
    nh = HEADER_INTS if ver >= 19 else HEADER_INTS_V18 if ver == 18 else HEADER_INTS_V17 if ver == 17 else HEADER_INTS_V16 if ver == 16 else HEADER_INTS_V15 if ver == 15 else HEADER_INTS_V14 if ver == 14 else HEADER_INTS_V13
    a = np.zeros(HEADER_INTS, np.int32); a[:nh] = np.frombuffer(buf, dtype=np.int32, count=nh)
    n, m = int(a[2]), int(a[3])
    off = nh * 4

    def take(dtype, count, shape):
        nonlocal off
        arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off).reshape(shape)
        off += count * 4
        return arr

    tok_ints = take(np.int32, n * TOK_INTS, (n, TOK_INTS))
    ntf = tok_feats_n(ver)
    tok_feats = take(np.float32, n * ntf, (n, ntf))
    if ntf < TOK_FEATS:         # 旧版本的帧：新加的记录特征补 0
        tok_feats = np.pad(tok_feats, ((0, 0), (0, TOK_FEATS - ntf)))
    tok_priv = (np.broadcast_to(np.float32(0), (n, TOK_PRIV)) if compact and ver >= FIRST_PUBLIC_FORMAT else
                np.zeros((n, TOK_PRIV), np.float32) if ver >= FIRST_PUBLIC_FORMAT
                else take(np.float32, n * TOK_PRIV, (n, TOK_PRIV)))
    cand_ints = take(np.int32, m * CAND_INTS, (m, CAND_INTS))
    ncf = (PUBLIC_CAND_FEATS if ver >= FIRST_PUBLIC_FORMAT else CAND_FEATS if ver == 29 else
           CAND_FEATS_V28 if ver >= 26 else CAND_FEATS_V25 if ver >= 19 else CAND_FEATS_V18)
    cand_feats = take(np.float32, m * ncf, (m, ncf))
    if ncf < CAND_FEATS and not (compact and ver >= FIRST_PUBLIC_FORMAT):
        cand_feats = np.pad(cand_feats, ((0, 0), (0, CAND_FEATS - ncf)))
    map_paths = None
    if ver == FORMAT_MAP_PATHS and a[1] == DecisionKind.MAP:
        width, raw_count, paths, microseconds, free_uses = map(int, take(np.int32, 5, (5,)))
        dense = None
        if compact and paths:
            length = int(np.frombuffer(buf, dtype=np.int32, count=1, offset=off)[0])
            count = paths * (1 + 2 * length)
            if 1 <= length <= width and off + 4 * count <= len(buf):
                rows = np.frombuffer(buf, dtype=np.int32, count=count, offset=off).reshape(paths, 1 + 2 * length)
                if np.all(rows[:, 0] == length):
                    dense = MapPathData(rows[:, 0], rows[:, 1:1 + length], rows[:, 1 + length:], raw_count,
                                        microseconds, free_uses, width)
                    off += 4 * count
        if dense is None:
            lengths = np.empty(paths, np.int32)
            types = np.zeros((paths, width), np.int32)
            representatives = []
            for row in range(paths):
                length = int(take(np.int32, 1, (1,))[0])
                if not 1 <= length <= width:
                    raise ValueError(f"地图路径长度 {length} 超出 1–{width}")
                lengths[row] = length
                types[row, :length] = take(np.int32, length, (length,))
                representatives.append(tuple(map(int, take(np.int32, length, (length,)))))
            dense = MapPathData(lengths, types, tuple(representatives), raw_count, microseconds, free_uses)
        map_paths = dense
    boss_node_id, free_travel_uses = None, 0
    if ver >= 32 and a[1] == DecisionKind.MAP:
        boss_node_id, free_travel_uses = map(int, take(np.int32, 2, (2,)))
    elif ver >= 32 and a[1] == DecisionKind.EVENT and a[18] == 1:
        boss_node_id, free_travel_uses = map(int, a[19:21])
    label_len = int(np.frombuffer(buf, dtype=np.int32, count=1, offset=off)[0])
    off += 4
    labels = json.loads(buf[off:off + label_len].decode("utf-8")) if label_len else []
    off += label_len
    extra = None
    if len(buf) >= off + 4:
        extra_len = int(np.frombuffer(buf, dtype=np.int32, count=1, offset=off)[0])
        extra = json.loads(buf[off + 4:off + 4 + extra_len].decode("utf-8"))
    return Obs(a, tok_ints, tok_feats, tok_priv, cand_ints, cand_feats, labels, extra, map_paths, len(buf) + 4,
               boss_node_id, free_travel_uses)

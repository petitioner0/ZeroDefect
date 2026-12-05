"""格式 30 的公开视图。内容 ID 跨帧复用，实例引用只在当前帧内有效。"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar, Mapping, NewType

from .protocol import ActionKind, MapPathData, Obs, TokenKind, Zone

ContentId = NewType("ContentId", int)
InstanceId = NewType("InstanceId", int)


@dataclass(frozen=True)
class EntityVocabulary:
    """引擎词表和别名。名称只用于查询与诊断。"""

    keys: tuple[str, ...]
    aliases: Mapping[str, int] = field(repr=False)
    _ids: Mapping[str, int] = field(init=False, repr=False, compare=False)
    PAD: ClassVar[ContentId] = ContentId(0)
    UNKNOWN: ClassVar[ContentId] = ContentId(1)

    def __post_init__(self) -> None:
        object.__setattr__(self, "aliases", MappingProxyType(dict(self.aliases)))
        object.__setattr__(self, "_ids", {key: i for i, key in enumerate(self.keys)} | self.aliases)

    def __len__(self) -> int:
        return len(self.keys)

    def id_for(self, key: str | None) -> ContentId:
        return self.PAD if key is None else ContentId(self._ids.get(key, self.UNKNOWN))

    def key_for(self, content_id: ContentId) -> str:
        if not 0 <= content_id < len(self):
            raise IndexError(content_id)
        return self.keys[content_id]


@dataclass(frozen=True)
class EntityObservation:
    instance_id: InstanceId
    kind: TokenKind
    content_id: ContentId
    zone: Zone
    owner: InstanceId | None
    auxiliary_content_id: ContentId

    @classmethod
    def from_obs(cls, obs: Obs, row: int) -> EntityObservation:
        obs._require_public()
        if not 0 <= row < len(obs.tok_ints):
            raise IndexError(row)
        kind, content, zone, owner, aux = (int(i) for i in obs.tok_ints[row])
        return cls(InstanceId(row), TokenKind(kind), ContentId(content), Zone(zone),
                   InstanceId(owner) if owner >= 0 else None, ContentId(aux))


def _rows(obs: Obs, kind: TokenKind, zone: Zone | None = None):
    for row, (k, _, z, _, _) in enumerate(obs.tok_ints):
        if k == kind and (zone is None or z == zone):
            yield row


NodeId = NewType("NodeId", int)


def _node_id(coord: tuple[int, int]) -> NodeId:
    row, col = coord
    return NodeId((row << 16) | (col & 0xffff))


@dataclass(frozen=True)
class MapPathCandidate:
    node_type_ids: tuple[ContentId, ...]
    length: int
    valid_mask: tuple[bool, ...]
    next_node_id: NodeId
    representative_node_ids: tuple[NodeId, ...]

    @classmethod
    def from_data(cls, paths: MapPathData, row: int) -> MapPathCandidate:
        ids = tuple(ContentId(int(i)) for i in paths.node_type_ids[row])
        ids += (ContentId(0),) * (paths.max_length - len(ids))
        length = int(paths.lengths[row])
        representative = tuple(NodeId(int(i)) for i in paths.representative_node_ids[row][:length])
        return cls(ids, length, tuple(i < length for i in range(len(ids))), representative[0], representative)


@dataclass(frozen=True)
class ActionCandidate:
    action_index: int
    kind: ActionKind
    source: InstanceId | None
    target: InstanceId | None
    content_id: ContentId
    price: int | None = None
    bundle_index: int | None = None
    cell: tuple[int, int] | None = None
    tool: int | None = None
    path: MapPathCandidate | None = None

    @classmethod
    def from_obs(cls, obs: Obs, row: int) -> ActionCandidate:
        obs._require_public()
        if not 0 <= row < obs.num_actions:
            raise IndexError(row)
        act, a, b, content, _ = (int(v) for v in obs.cand_ints[row])
        p0, p1, p2 = (int(v) for v in obs.cand_feats[row, :3])
        kind = ActionKind(act)
        path = (MapPathCandidate.from_data(obs.map_paths, row)
                if kind == ActionKind.MAP_MOVE and obs.map_paths is not None else None)
        return cls(row, kind, InstanceId(a) if a >= 0 else None, InstanceId(b) if b >= 0 else None, ContentId(content),
                   price=p0 if kind == ActionKind.BUY else None,
                   bundle_index=p0 if kind == ActionKind.PICK_BUNDLE else None,
                   cell=(p0, p1) if kind == ActionKind.MINIGAME_CELL else None,
                   tool=p2 if kind == ActionKind.MINIGAME_CELL else None, path=path)


@dataclass(frozen=True)
class CardObservation:
    entity: EntityObservation
    energy_cost: int
    energy_x: bool
    star_cost: int
    upgrade_level: int
    star_x: bool
    temporary_retain: bool
    temporary_sly: bool
    exhaust_on_next_play: bool
    growth: float
    known_draw_position: int | None
    replay_count: int
    extra_replay_this_turn: int
    enchantment_amount: int
    enchantment_disabled: bool
    price: int
    deck_backed: bool

    @classmethod
    def from_obs(cls, obs: Obs, row: int) -> CardObservation:
        f = obs.tok_feats[row]
        return cls(EntityObservation.from_obs(obs, row), int(f[0]), bool(f[1]), int(f[2]), int(f[3]),
                   bool(f[4]), bool(f[5]), bool(f[6]), bool(f[7]), float(f[8]), int(f[10]) or None, int(f[11]),
                   int(f[12]), int(f[13]), bool(f[9]), int(f[14]), bool(f[15]))


@dataclass(frozen=True)
class CreatureObservation:
    entity: EntityObservation
    hp: int | None
    max_hp: int | None
    block: int
    alive: bool
    hittable: bool
    is_player: bool
    reviving: bool
    phase: int

    @classmethod
    def from_obs(cls, obs: Obs, row: int) -> CreatureObservation:
        f = obs.tok_feats[row]
        return cls(EntityObservation.from_obs(obs, row), int(f[0]) if f[7] else None, int(f[1]) if f[7] else None,
                   int(f[2]), bool(f[3]), bool(f[4]), bool(f[5]), bool(f[6]), int(f[8]))


@dataclass(frozen=True)
class PowerObservation:
    entity: EntityObservation
    amount: float
    display_amount: float


@dataclass(frozen=True)
class IntentObservation:
    entity: EntityObservation
    damage_per_hit: int | None
    hits: int
    status_count: int


@dataclass(frozen=True)
class OrbObservation:
    entity: EntityObservation
    slot: int
    passive: float
    evoke: float


@dataclass(frozen=True)
class CombatObservation:
    turn: int
    energy: int
    max_energy: int
    stars: int
    orb_capacity: int
    arrow_slots: int
    available_arrows: int
    creatures: tuple[CreatureObservation, ...]
    powers: tuple[PowerObservation, ...]
    intents: tuple[IntentObservation, ...]
    orbs: tuple[OrbObservation, ...]
    cards: tuple[CardObservation, ...]

    @classmethod
    def from_obs(cls, obs: Obs) -> CombatObservation:
        obs._require_public()
        g = obs.tok_feats[0]
        f = obs.tok_feats
        return cls(int(g[9]), int(g[6]), int(g[7]), int(g[8]), int(g[10]), int(g[15]), int(g[16]),
                   tuple(CreatureObservation.from_obs(obs, i) for i in _rows(obs, TokenKind.CREATURE)),
                   tuple(PowerObservation(EntityObservation.from_obs(obs, i), float(f[i, 0]), float(f[i, 2]))
                         for i in _rows(obs, TokenKind.POWER) if obs.tok_ints[int(obs.tok_ints[i, 3]), 0] == TokenKind.CREATURE),
                   tuple(IntentObservation(EntityObservation.from_obs(obs, i), int(f[i, 0]) if f[i, 1] else None,
                                           int(f[i, 1]), int(f[i, 2])) for i in _rows(obs, TokenKind.MOVE)),
                   tuple(OrbObservation(EntityObservation.from_obs(obs, i), int(f[i, 0]), float(f[i, 1]), float(f[i, 2]))
                         for i in _rows(obs, TokenKind.ORB)),
                   tuple(CardObservation.from_obs(obs, i) for i in _rows(obs, TokenKind.CARD)
                         if obs.tok_ints[i, 2] in (Zone.HAND, Zone.DRAW, Zone.DISCARD, Zone.EXHAUST, Zone.PLAY)))

    def cards_in(self, zone: Zone) -> tuple[CardObservation, ...]:
        return tuple(card for card in self.cards if card.entity.zone == zone)


@dataclass(frozen=True)
class RelicObservation:
    entity: EntityObservation
    counter: int | None
    used_up: bool
    wax: bool
    disabled: bool
    active: bool


@dataclass(frozen=True)
class PotionObservation:
    entity: EntityObservation
    slot: int


@dataclass(frozen=True)
class ResourceObservation:
    character_id: ContentId
    hp: int
    max_hp: int
    gold: int
    ascension: int
    potion_slots: int
    deck: tuple[CardObservation, ...]
    relics: tuple[RelicObservation, ...]
    potions: tuple[PotionObservation, ...]

    @classmethod
    def from_obs(cls, obs: Obs) -> ResourceObservation:
        obs._require_public()
        f = obs.tok_feats
        return cls(ContentId(int(obs.tok_ints[0, 1])), obs.hp, obs.max_hp, obs.gold, int(f[0, 2]), int(f[0, 11]),
                   tuple(CardObservation.from_obs(obs, i) for i in _rows(obs, TokenKind.CARD, Zone.DECK)),
                   tuple(RelicObservation(EntityObservation.from_obs(obs, i), int(f[i, 0]) if f[i, 1] else None,
                                          bool(f[i, 2]), bool(f[i, 3]), bool(f[i, 4]), bool(f[i, 5]))
                         for i in _rows(obs, TokenKind.RELIC, Zone.ALLY)),
                   tuple(PotionObservation(EntityObservation.from_obs(obs, i), int(f[i, 0]))
                         for i in _rows(obs, TokenKind.POTION, Zone.ALLY)))


@dataclass(frozen=True)
class MapNode:
    entity: EntityObservation
    coord: tuple[int, int]
    visited: bool
    selectable: bool
    current: bool
    children: tuple[tuple[int, int], ...]

    @property
    def node_id(self) -> NodeId:
        return _node_id(self.coord)

    @property
    def node_type_id(self) -> ContentId:
        return self.entity.content_id

    @property
    def layer(self) -> int:
        return self.coord[0]

    @property
    def successor_ids(self) -> tuple[NodeId, ...]:
        return tuple(_node_id(child) for child in self.children)


@dataclass(frozen=True)
class MapPathStats:
    raw_count: int
    compressed_count: int
    max_length: int
    elapsed_microseconds: int


@dataclass(frozen=True)
class MapObservation:
    act: int
    floor: int
    act_id: ContentId
    boss_ids: tuple[ContentId, ...]
    nodes: tuple[MapNode, ...]
    free_travel_uses: int = 0
    path_stats: MapPathStats | None = None
    boss_node_id: NodeId | None = None

    def free_travel_successor_ids(self, node: MapNode) -> tuple[NodeId, ...]:
        """消耗一次当前公开飞靴次数可多走的边。"""
        if not self.free_travel_uses:
            return ()
        return tuple(other.node_id for other in self.nodes
                     if other.layer == node.layer + 1 and other.coord not in node.children)

    @classmethod
    def from_obs(cls, obs: Obs) -> MapObservation:
        obs._require_public()
        nodes = []
        for row in _rows(obs, TokenKind.MAP_NODE):
            f = obs.tok_feats[row]
            children = tuple((int(f[i]), int(f[i + 1])) for i in range(6, 6 + 2 * int(f[5]), 2))
            nodes.append(MapNode(EntityObservation.from_obs(obs, row), (int(f[0]), int(f[1])),
                                 bool(f[2]), bool(f[3]), bool(f[4]), children))
        paths = obs.map_paths
        stats = None if paths is None else MapPathStats(paths.raw_count, len(paths.lengths),
                                                        paths.max_length, paths.elapsed_microseconds)
        return cls(obs.act, obs.floor, ContentId(int(obs.tok_ints[0, 4])),
                   tuple(ContentId(i) for i in obs.bosses if i), tuple(nodes),
                   obs.map_free_travel_uses if paths is None else paths.free_travel_uses, stats,
                   NodeId(obs.map_boss_node_id) if obs.map_boss_node_id is not None else None)

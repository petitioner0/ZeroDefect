"""Role-specific projections of the public engine frame, before tensor batching."""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

from sts2env.observation import _node_id
from sts2env import ActionCandidate, ActionKind, DecisionKind, MapObservation, NodeId, Obs, TokenKind, Zone


class Context(IntEnum):
    NONE = 0
    PLAYER = 19
    FIRST_BOSS = 20
    SECOND_BOSS = 21
    CURRENT_PATH = 22
    FUTURE_PATH = 23
    SELECTED = 24
    SHOP = 25
    REWARD = 26
    HINT = 27
    HIDDEN_CELL = 28
    REVEALED_EMPTY = 29
    REVEALED_ITEM = 30
    FACING_LEFT = 31
    FACING_RIGHT = 32
    # 33 and 34 are retired. Keep all other context IDs stable for the PPO models.
    MAP_GRAPH = 35
    SELECTABLE = 36  # Base for one variant per Zone.
    PAGE = 56       # Base for one variant per DecisionKind and RoomType.


ROOM_TYPES = 9
CONTEXT_COUNT = Context.PAGE + (max(DecisionKind) + 1) * ROOM_TYPES


@dataclass(frozen=True, slots=True)
class Entity:
    kind: str
    content_id: int = 0
    context: int = Context.NONE
    numbers: tuple[float, ...] = ()
    ref: int = -1
    owner: int = -1
    distance: int | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    kind: int
    source: int
    target: int
    content_id: int = 0
    tool: int | None = None


class _Row(NamedTuple):
    ref: int
    kind: int
    content: int
    zone: int
    owner: int
    aux: int
    values: tuple[float, ...]

    def token(self, kind: str, numbers: tuple[float, ...] = (), *, context: int | None = None) -> Entity:
        return Entity(kind, self.content, self.zone if context is None else context, numbers, self.ref, self.owner)

    def attachment(self, kind: str, content_id: int = 0, numbers: tuple[float, ...] = ()) -> Entity:
        return Entity(kind, content_id, self.zone, numbers, owner=self.ref)


class _Frame:
    def __init__(self, obs: Obs, *, resource: bool = False) -> None:
        obs._require_public()
        self.rows = tuple(_Row(i, *fields, values) for i, (fields, values) in
                          enumerate(zip(obs.tok_ints.tolist(), obs.tok_feats.tolist())))
        self.global_row = next(row for row in self.rows if row.kind == TokenKind.GLOBAL)
        # Bundles and minigames need the extended candidate payload. Other
        # resource pages only consume the four public integer columns.
        if resource and obs.format_version == 32 and obs.decision not in (DecisionKind.BUNDLE, DecisionKind.MINIGAME):
            self.actions = tuple(Candidate(kind, source, target, content)
                                 for kind, source, target, content in obs.cand_ints[:obs.num_actions, :4].tolist())
        else:
            self.actions = obs.actions
        self.selection_refs = {a.source for a in self.actions if a.kind == ActionKind.SELECT_CARD}
        self.by_owner: dict[int, list[_Row]] = {}
        for row in self.rows:
            if row.owner >= 0:
                self.by_owner.setdefault(row.owner, []).append(row)


_KEYS = (Path(__file__).resolve().parents[2] / "engine" / "catalog" / "vocab.txt").read_text(
    encoding="utf-8").splitlines()
_IDS = {key: i for i, key in enumerate(_KEYS)}
_PERSISTENT_GROWTH = {_IDS["CARD.GENETIC_ALGORITHM"]}
_COMBAT_GROWTH = _PERSISTENT_GROWTH | {_IDS[f"CARD.{name}"] for name in ("CLAW", "RAMPAGE", "MAUL", "SOVEREIGN_BLADE")}
_TINKER_TYPES = {i for i, key in enumerate(_KEYS) if key.startswith("TINKER:TYPE.")}
_CARD_REWARD = _IDS["REWARD:CardReward"]
_GOLD_REWARD = _IDS["REWARD:GoldReward"]
CARD_REWARD_SKIP_ID = _IDS["ALT:SKIP"]
SHOP_CARD_REMOVAL_ID = _IDS["SHOP:CARD_REMOVAL"]
_CRYSTAL_SPHERE = _IDS["EVENT.CRYSTAL_SPHERE"]
_COMBAT_PILES = {Zone.HAND, Zone.DRAW, Zone.DISCARD, Zone.EXHAUST, Zone.PLAY}
_REWARD_ZONES = {Zone.REWARD_GROUP1, Zone.REWARD_GROUP2, Zone.REWARD_GROUP3}
_OFFERS = {Zone.OFFER, Zone.PACK1, Zone.PACK2, *_REWARD_ZONES}


def _candidate(action: ActionCandidate) -> Candidate:
    return Candidate(int(action.kind), -1 if action.source is None else action.source,
                     -1 if action.target is None else action.target, action.content_id, action.tool)


def _campaign(frame: _Frame, obs: Obs, *, include_act: bool = True) -> tuple[Entity, ...]:
    tokens = [Entity("act", frame.global_row.aux)] if include_act and frame.global_row.aux else []
    tokens.extend(Entity("boss", content, context) for content, context in
                  zip(obs.bosses, (Context.FIRST_BOSS, Context.SECOND_BOSS)) if content)
    return tuple(tokens)


def _card(frame: _Frame, row: _Row, *, combat: bool = False, context: int | None = None) -> list[Entity]:
    f = row.values
    if row.kind == TokenKind.SELECTED_CARD:
        context = Context.SELECTED
    elif row.ref in frame.selection_refs:
        context = Context.SELECTABLE + row.zone
    if combat:
        numbers = tuple(f[i] for i in (0, 1, 2, 4, 3, 5, 6, 7, 11, 12, 15))
    else:
        numbers = (f[3],)
    tokens = [row.token("card", numbers, context=context)]
    if row.content in (_COMBAT_GROWTH if combat else _PERSISTENT_GROWTH):
        tokens.append(row.attachment("growth", numbers=(f[8],)))
    if combat and f[10]:
        tokens.append(row.attachment("known_draw", numbers=(f[10],)))
    if row.aux:
        tokens.append(row.attachment("enchantment", row.aux, (f[13], f[9])))
    for child in frame.by_owner.get(row.ref, ()):
        if child.kind != TokenKind.POWER:
            continue
        if child.content in _TINKER_TYPES:
            tokens.append(child.token("customization", tuple(child.values[:2])))
            if child.aux:
                tokens.append(row.attachment("rider", child.aux))
        else:
            tokens.append(child.token("affliction", (child.values[0],)))
    return tokens


def _relic(row: _Row, *, combat: bool = False, context: int | None = None) -> list[Entity]:
    f = row.values
    tokens = [row.token("relic", tuple(f[2:6] if combat else f[2:5]), context=context)]
    if f[1 if combat else 6]:
        tokens.append(row.attachment("counter", numbers=(f[0],)))
    if f[9]:
        tokens.append(row.attachment("relic_hp", numbers=tuple(f[8:10])))
    return tokens


def _inventory(frame: _Frame) -> tuple[Entity, ...]:
    tokens = []
    for row in frame.rows:
        if row.kind == TokenKind.CARD and row.zone == Zone.DECK:
            tokens.extend(_card(frame, row))
        elif row.kind == TokenKind.RELIC and row.zone == Zone.ALLY:
            tokens.extend(_relic(row))
        elif row.kind == TokenKind.POTION and row.zone == Zone.ALLY:
            tokens.append(row.token("potion"))
    return tuple(tokens)


def _selection(frame: _Frame) -> tuple[Entity, ...]:
    tokens = []
    for row in frame.rows:
        if row.kind == TokenKind.SELECT_PROMPT:
            tokens.append(row.token("selection", tuple(row.values[7:11])))
            if row.aux:
                tokens.append(row.attachment("hint", row.aux))
            tokens.extend(child.token("hint") for child in frame.by_owner.get(row.ref, ()))
    return tuple(tokens)


def _path(nodes: tuple[int, ...]) -> tuple[Entity, ...]:
    return tuple(Entity("path", content, Context.CURRENT_PATH if i == 0 else Context.FUTURE_PATH, distance=i)
                 for i, content in enumerate(nodes))


def _player_state_features(obs: Obs) -> tuple[float, int, int, int]:
    hp, max_hp = obs.hp, obs.max_hp
    deck = (obs.tok_ints[:, 0] == TokenKind.CARD) & (obs.tok_ints[:, 2] == Zone.DECK)
    return (hp / max_hp if max_hp > 0 else 0.0, max(0, max_hp - hp), int(deck.sum()),
            int((deck & (obs.tok_feats[:, 3] > 0)).sum()))


@dataclass(frozen=True, slots=True)
class CombatObservation:
    state: Entity
    resources: tuple[Entity, ...]
    battle: tuple[Entity, ...]
    selection: tuple[Entity, ...]
    actions: tuple[Candidate, ...]
    strategic_path: tuple[Entity, ...]

    @classmethod
    def from_frame(cls, obs: Obs, strategic_path: tuple[int, ...] = ()) -> CombatObservation:
        if obs.decision != DecisionKind.COMBAT and not (
            obs.decision == DecisionKind.CARD_SELECT and obs.in_combat
        ):
            raise ValueError("Combat 观测需要战斗或战斗内选牌决策")
        frame = _Frame(obs)
        g = frame.global_row.values
        state = frame.global_row.token("state", (g[9], g[6], g[7], *_player_state_features(obs)),
                                       context=Context.PAGE + obs.decision * ROOM_TYPES)
        campaign = _campaign(frame, obs, include_act=any(row.kind == TokenKind.MAP_NODE for row in frame.rows))
        resources = [Entity("run", numbers=(g[3], g[2], g[11])), *campaign]
        battle = []
        if g[8] or frame.global_row.content == _IDS["CHARACTER.REGENT"] or any(
            row.kind == TokenKind.CARD and row.zone in _COMBAT_PILES and (row.values[2] or row.values[4])
            for row in frame.rows
        ):
            battle.append(Entity("stars", numbers=(g[8],)))
        if g[10] or frame.global_row.content == _IDS["CHARACTER.DEFECT"]:
            battle.append(Entity("orb_capacity", numbers=(g[10],)))
        if g[15] or frame.global_row.content == _IDS["CHARACTER.FOOL"]:
            battle.append(Entity("arrows", numbers=tuple(g[15:17])))
        for row in frame.rows:
            f = row.values
            if row.kind == TokenKind.CREATURE:
                battle.append(row.token("creature", tuple(f[i] for i in (0, 1, 7, 2, 3, 4, 6)),
                                        context=Context.PLAYER if f[5] else row.zone))
                if f[9] or f[8]:
                    battle.append(row.attachment("phase", numbers=(f[8],)))
                for child in frame.by_owner.get(row.ref, ()):
                    cf = child.values
                    if child.kind == TokenKind.POWER:
                        facing = Context.FACING_LEFT if cf[8] == 1 else Context.FACING_RIGHT
                        battle.append(child.token("power", (cf[0], cf[2]), context=facing if cf[8] else child.zone))
                        if child.content == _IDS["POWER.IMPALED_POWER"]:
                            battle.append(child.attachment("impaled", numbers=tuple(cf[9:11])))
                    elif child.kind == TokenKind.MOVE:
                        kind, numbers = ("attack_intent", tuple(cf[:2])) if cf[1] else (
                            ("status_intent", (cf[2],)) if cf[2] else ("intent", ()))
                        battle.append(child.token(kind, numbers))
                    elif child.kind == TokenKind.ORB:
                        battle.append(child.token("orb", tuple(cf[:3])))
            elif row.kind in (TokenKind.CARD, TokenKind.SELECTED_CARD) and (
                row.zone in _COMBAT_PILES or row.ref in frame.selection_refs or row.kind == TokenKind.SELECTED_CARD
            ):
                battle.extend(_card(frame, row, combat=True))
            elif row.kind == TokenKind.RELIC and row.zone == Zone.ALLY:
                resources.extend(_relic(row, combat=True))
            elif row.kind == TokenKind.POTION and row.zone == Zone.ALLY:
                resources.append(row.token("potion"))
        return cls(state, tuple(resources), tuple(battle), _selection(frame), tuple(map(_candidate, frame.actions)),
                   _path(strategic_path))


@dataclass(frozen=True, slots=True)
class ResourceObservation:
    state: Entity
    inventory: tuple[Entity, ...]
    page: tuple[Entity, ...]
    actions: tuple[Candidate, ...]
    strategic_path: tuple[Entity, ...]

    @classmethod
    def from_frame(cls, obs: Obs, strategic_path: tuple[int, ...] = ()) -> ResourceObservation:
        if obs.decision in {DecisionKind.COMBAT, DecisionKind.MAP, DecisionKind.GAME_OVER, DecisionKind.STUCK} or (
            obs.decision == DecisionKind.CARD_SELECT and obs.in_combat
        ):
            raise ValueError("Resource 观测需要资源或战斗外选牌决策")
        frame = _Frame(obs, resource=True)
        g = frame.global_row.values
        inventory = _inventory(frame)
        state = frame.global_row.token(
            "state", (obs.hp, obs.max_hp, obs.gold, g[2], obs.floor, g[11], *_player_state_features(obs)),
            context=Context.PAGE + obs.decision * ROOM_TYPES + int(g[14]),
        )
        page, actions = _resource_page(frame, obs.decision)
        return cls(state, (*_campaign(frame, obs), *inventory), page, actions, _path(strategic_path))


def _resource_page(frame: _Frame, decision: DecisionKind) -> tuple[tuple[Entity, ...], tuple[Candidate, ...]]:
    tokens = list(_selection(frame))
    next_ref = len(frame.rows)
    groups = {row.zone: row.ref for row in frame.rows if row.kind == TokenKind.OPTION and row.content == _CARD_REWARD}
    chosen_group = next_ref if decision == DecisionKind.CARD_REWARD else -1
    if chosen_group >= 0:
        tokens.append(Entity("reward_group", _CARD_REWARD, Context.SELECTABLE, ref=chosen_group))
        next_ref += 1
    bundles = {}
    cells = {}
    selected_cards = {a.source for a in frame.actions if a.kind == ActionKind.PICK_CARD_REWARD}
    referenced = {i for a in frame.actions for i in (a.source, a.target) if i is not None}
    for row in frame.rows:
        f = row.values
        if row.kind == TokenKind.CARD and row.zone == Zone.DECK:
            continue
        if row.kind in (TokenKind.RELIC, TokenKind.POTION) and row.zone == Zone.ALLY:
            continue
        if row.kind == TokenKind.SPHERE_CELL:
            cells[(int(f[0]), int(f[1]))] = row.ref
            context = Context.REVEALED_ITEM if f[2] else Context.REVEALED_EMPTY
            tokens.append(row.token("cell", tuple(f[:2]), context=context))
        elif row.kind == TokenKind.EVENT_PARAMETER:
            tokens.append(row.token("event_parameter", (f[0],)))
        elif row.kind in (TokenKind.CARD, TokenKind.SELECTED_CARD) and (row.zone in _OFFERS or row.ref in referenced):
            if row.zone in (Zone.PACK1, Zone.PACK2):
                bundle = row.zone - Zone.PACK1
                if bundle not in bundles:
                    bundles[bundle] = next_ref
                    tokens.append(Entity("bundle", ref=next_ref))
                    next_ref += 1
                row = row._replace(owner=bundles[bundle])
            elif row.ref in selected_cards:
                row = row._replace(owner=chosen_group)
            elif row.zone in _REWARD_ZONES and row.owner < 0:
                row = row._replace(owner=groups.get(row.zone, -1))
            tokens.extend(_card(frame, row, context=Context.SHOP if decision == DecisionKind.SHOP else None))
        elif row.kind == TokenKind.RELIC and (row.zone in _OFFERS or row.ref in referenced):
            tokens.extend(_relic(row, context=Context.SHOP if decision == DecisionKind.SHOP else None))
        elif row.kind == TokenKind.POTION and (row.zone in _OFFERS or row.ref in referenced):
            tokens.append(row.token("potion", context=Context.SHOP if decision == DecisionKind.SHOP else row.zone))
        elif row.kind == TokenKind.OPTION:
            if decision == DecisionKind.EVENT:
                tokens.append(row.token("event_option", tuple(f[:2])))
                if row.aux:
                    tokens.append(row.attachment("hint", row.aux))
                tokens.extend(child.token("hint") for child in frame.by_owner.get(row.ref, ())
                              if child.kind == TokenKind.POWER)
            elif decision == DecisionKind.MINIGAME and row.content == _CRYSTAL_SPHERE:
                tokens.append(row.token("board", tuple(f[:3])))
            elif row.content == _CARD_REWARD:
                tokens.append(row.token("reward_group", context=Context.REWARD))
            elif row.content == _GOLD_REWARD:
                tokens.append(row.token("gold_reward", (f[0],), context=Context.REWARD))
            else:
                tokens.append(row.token("option", context=Context.SHOP if decision == DecisionKind.SHOP else row.zone))
        if decision == DecisionKind.SHOP and row.zone == Zone.OFFER and row.kind in (
            TokenKind.CARD, TokenKind.RELIC, TokenKind.POTION, TokenKind.OPTION
        ):
            price_col = {TokenKind.CARD: 14, TokenKind.RELIC: 10, TokenKind.POTION: 2, TokenKind.OPTION: 0}
            tokens.append(row.attachment("price", numbers=(f[price_col[row.kind]],)))

    actions = []
    for original in frame.actions:
        action = original if isinstance(original, Candidate) else _candidate(original)
        if original.kind == ActionKind.PICK_BUNDLE:
            if original.bundle_index not in bundles:
                bundles[original.bundle_index] = next_ref
                tokens.append(Entity("bundle", ref=next_ref))
                next_ref += 1
            action = replace(action, source=bundles[original.bundle_index])
        elif original.kind == ActionKind.MINIGAME_CELL:
            if original.cell not in cells:
                cells[original.cell] = next_ref
                tokens.append(Entity("cell", context=Context.HIDDEN_CELL, numbers=original.cell, ref=next_ref))
                next_ref += 1
            action = replace(action, source=cells[original.cell])
        actions.append(action)
    return tuple(tokens), tuple(actions)


@dataclass(frozen=True, slots=True)
class MapPolicyObservation:
    state: Entity
    inventory: tuple[Entity, ...]
    nodes: tuple[Entity, ...]
    map: MapObservation
    legal_nodes: tuple[NodeId, ...]

    @classmethod
    def from_frame(cls, obs: Obs) -> MapPolicyObservation:
        state, inventory, nodes, legal, _, _ = project_map_tokens(obs)
        return cls(state, inventory, nodes, obs.map, legal)


def project_map_tokens(obs: Obs):
    """Read dynamic map data once, without rebuilding permanent edges on a cache hit."""
    if obs.decision != DecisionKind.MAP and not obs.ancient_relic_offer:
        raise ValueError("Map 观测需要地图决策或先古遗物选择")
    frame = _Frame(obs)
    g = frame.global_row.values
    boots = obs.map_free_travel_uses if obs.map_paths is None else obs.map_paths.free_travel_uses
    numbers = (obs.hp, obs.max_hp, obs.gold, g[2], obs.floor, g[11], boots,
               *_player_state_features(obs), int(obs.ancient_relic_offer), obs.act)
    state = frame.global_row.token("state", numbers)
    inventory = (*_campaign(frame, obs), *_inventory(frame))
    nodes = []
    node_ids = {}
    offsets = {}
    selectable = []
    current = None
    for row in frame.rows:
        if row.kind != TokenKind.MAP_NODE:
            continue
        f = row.values
        node = _node_id((int(f[0]), int(f[1])))
        node_ids[row.ref] = node
        offsets[node] = 1 + len(inventory) + len(nodes)
        if f[3]:
            selectable.append(node)
        if f[4]:
            current = node
        nodes.append(row.token("node", (f[0], f[2], f[3], f[4]), context=Context.MAP_GRAPH))
        if row.aux:
            nodes.append(row.attachment("quest", row.aux))
        nodes.extend(child.token("quest") for child in frame.by_owner.get(row.ref, ()))
    legal = (tuple(selectable) if obs.ancient_relic_offer else
             tuple(node_ids[a.source] for a in frame.actions if a.kind == ActionKind.MAP_MOVE))
    return state, inventory, tuple(nodes), legal, current, offsets

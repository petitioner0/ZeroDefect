"""Project public Combat frames directly into typed columns and a model batch."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from sts2env import ActionKind, DecisionKind, Obs, TokenKind, Zone

from .policy_observation import Context, ROOM_TYPES, _COMBAT_GROWTH, _COMBAT_PILES, _IDS, _TINKER_TYPES, _player_state_features
from .policy_tokens import StateTokens


COMBAT_FIELDS = dict(
    state=7, run=3, act=0, boss=0, creature=7, phase=1, power=2, impaled=2,
    attack_intent=2, status_intent=1, intent=0, stars=1, orb_capacity=1, arrows=2, orb=3,
    card=11, growth=1, known_draw=1, enchantment=2, affliction=1, customization=2, rider=0,
    relic=4, counter=1, relic_hp=2, potion=0, selection=4, hint=0, path=0,
)

_KINDS = {name: i for i, name in enumerate(COMBAT_FIELDS, 1)}
_NAMES = tuple(COMBAT_FIELDS)
_NUMERIC_WIDTH = max(COMBAT_FIELDS.values())
_PILES = tuple(_COMBAT_PILES)
_GROWTH = tuple(_COMBAT_GROWTH)
_TINKERS = tuple(_TINKER_TYPES)


def _project(observations: Sequence[Obs], paths: Sequence[tuple[int, ...]], lengths: np.ndarray,
             actions: np.ndarray, action_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    batch = np.arange(len(observations), dtype=np.int64)
    starts = np.cumsum(lengths) - lengths
    frame = np.repeat(batch, lengths)
    local = np.arange(len(frame)) - starts[frame]
    kind, content, zone, owner, aux = np.concatenate([obs.tok_ints for obs in observations]).T
    floats = np.concatenate([obs.tok_feats for obs in observations])
    if np.any(owner >= lengths[frame]):
        raise KeyError("Combat 所属引用超出了当前帧")
    owner = np.where(owner >= 0, owner + starts[frame], -1)

    selected = np.zeros(len(kind), dtype=np.bool_)
    selection = (actions[:, 0] == ActionKind.SELECT_CARD) & (actions[:, 1] >= 0)
    selected[actions[selection, 1] + starts[action_frames[selection]]] = True

    # Match the reference sections and order within each section. A child sorts after
    # its parent and the parent's own attachments, even when it precedes the parent on the wire.
    stride = 8 * (int(lengths.max()) + 1)
    section = stride * (int(lengths.max()) + 1)
    resource = section + local * stride
    battle = 3 * section + local * stride
    prompt = 4 * section + local * stride
    integers, numerics = [], []

    def emit(name, frames, order, ids=0, context=0, ref=-1, parent=-1, distance=-1, values=()):
        count = len(frames)
        if not count:
            return
        fields = np.empty((count, 8), dtype=np.int64)
        fields[:, 0] = frames
        fields[:, 1] = order
        fields[:, 2] = ids
        fields[:, 3] = _KINDS[name]
        fields[:, 4] = context
        fields[:, 5] = ref
        fields[:, 6] = parent
        fields[:, 7] = distance
        data = np.zeros((count, _NUMERIC_WIDTH), dtype=np.float32)
        width = COMBAT_FIELDS[name]
        if width:
            data[:, :width] = values
        integers.append(fields)
        numerics.append(data)

    def token(name, rows, order, columns=(), *, context=None):
        if rows.size:
            emit(name, frame[rows], order, content[rows], zone[rows] if context is None else context,
                 ref=rows, parent=owner[rows], values=floats[np.ix_(rows, columns)] if columns else ())

    def attachment(name, rows, order, columns=(), *, ids=0):
        if rows.size:
            emit(name, frame[rows], order, ids, zone[rows], parent=rows,
                 values=floats[np.ix_(rows, columns)] if columns else ())

    g = np.flatnonzero(kind == TokenKind.GLOBAL)
    if not np.array_equal(frame[g], batch):
        raise ValueError("Combat 观测每帧需要一个全局记录")
    head = floats[g]
    decisions = np.asarray([obs.decision for obs in observations])
    emit("state", batch, 0, content[g], Context.PAGE + decisions * ROOM_TYPES,
         ref=g, parent=owner[g], values=np.column_stack((head[:, [9, 6, 7]],
                                                         [_player_state_features(obs) for obs in observations])))
    emit("run", batch, 1, values=head[:, [3, 2, 11]])
    has_map = np.zeros(len(batch), dtype=np.bool_)
    has_map[frame[kind == TokenKind.MAP_NODE]] = True
    act = has_map & (aux[g] != 0)
    emit("act", batch[act], 2, aux[g[act]])
    for index, (bosses, context) in enumerate(zip(np.asarray([o.bosses for o in observations]).T,
                                                  (Context.FIRST_BOSS, Context.SECOND_BOSS)), 3):
        present = bosses != 0
        emit("boss", batch[present], index, bosses[present], context)

    relics = np.flatnonzero((kind == TokenKind.RELIC) & (zone == Zone.ALLY))
    token("relic", relics, resource[relics], (2, 3, 4, 5))
    counters = relics[floats[relics, 1] != 0]
    attachment("counter", counters, resource[counters] + 1, (0,))
    relic_hp = relics[floats[relics, 9] != 0]
    attachment("relic_hp", relic_hp, resource[relic_hp] + 2, (8, 9))
    potions = np.flatnonzero((kind == TokenKind.POTION) & (zone == Zone.ALLY))
    token("potion", potions, resource[potions])

    pile_cards = (kind == TokenKind.CARD) & np.isin(zone, _PILES)
    stars = (head[:, 8] != 0) | (content[g] == _IDS["CHARACTER.REGENT"])
    stars[frame[pile_cards & ((floats[:, 2] != 0) | (floats[:, 4] != 0))]] = True
    emit("stars", batch[stars], 2 * section, values=head[stars, 8:9])
    orbs = (head[:, 10] != 0) | (content[g] == _IDS["CHARACTER.DEFECT"])
    emit("orb_capacity", batch[orbs], 2 * section + 1, values=head[orbs, 10:11])
    arrows = (head[:, 15] != 0) | (content[g] == _IDS["CHARACTER.FOOL"])
    emit("arrows", batch[arrows], 2 * section + 2, values=head[arrows, 15:17])

    creatures = kind == TokenKind.CREATURE
    rows = np.flatnonzero(creatures)
    token("creature", rows, battle[rows], (0, 1, 7, 2, 3, 4, 6),
          context=np.where(floats[rows, 5] != 0, Context.PLAYER, zone[rows]))
    phase = rows[(floats[rows, 8] != 0) | (floats[rows, 9] != 0)]
    attachment("phase", phase, battle[phase] + 1, (8,))

    children = np.flatnonzero(owner >= 0)
    creature_children = children[creatures[owner[children]]]
    creatures_order = battle[owner[creature_children]] + 8 * (local[creature_children] + 1)
    powers = kind[creature_children] == TokenKind.POWER
    rows = creature_children[powers]
    facing = floats[rows, 8]
    context = np.where(facing == 0, zone[rows], np.where(facing == 1, Context.FACING_LEFT, Context.FACING_RIGHT))
    token("power", rows, creatures_order[powers], (0, 2), context=context)
    impaled = content[rows] == _IDS["POWER.IMPALED_POWER"]
    attachment("impaled", rows[impaled], creatures_order[powers][impaled] + 1, (9, 10))
    move = kind[creature_children] == TokenKind.MOVE
    attack = move & (floats[creature_children, 1] != 0)
    status = move & ~attack & (floats[creature_children, 2] != 0)
    orb = kind[creature_children] == TokenKind.ORB
    token("attack_intent", creature_children[attack], creatures_order[attack], (0, 1))
    token("status_intent", creature_children[status], creatures_order[status], (2,))
    neutral = move & ~(attack | status)
    token("intent", creature_children[neutral], creatures_order[neutral])
    token("orb", creature_children[orb], creatures_order[orb], (0, 1, 2))

    cards = pile_cards | ((kind == TokenKind.CARD) & selected) | (kind == TokenKind.SELECTED_CARD)
    rows = np.flatnonzero(cards)
    context = np.where(kind[rows] == TokenKind.SELECTED_CARD, Context.SELECTED,
                       np.where(selected[rows], Context.SELECTABLE + zone[rows], zone[rows]))
    token("card", rows, battle[rows], (0, 1, 2, 4, 3, 5, 6, 7, 11, 12, 15), context=context)
    growth = rows[np.isin(content[rows], _GROWTH)]
    known = rows[floats[rows, 10] != 0]
    enchanted = rows[aux[rows] != 0]
    attachment("growth", growth, battle[growth] + 1, (8,))
    attachment("known_draw", known, battle[known] + 2, (10,))
    attachment("enchantment", enchanted, battle[enchanted] + 3, (13, 9), ids=aux[enchanted])
    card_children = children[cards[owner[children]] & (kind[children] == TokenKind.POWER)]
    child_order = battle[owner[card_children]] + 8 * (local[card_children] + 1)
    tinker = np.isin(content[card_children], _TINKERS)
    token("customization", card_children[tinker], child_order[tinker], (0, 1))
    token("affliction", card_children[~tinker], child_order[~tinker], (0,))
    rider = tinker & (aux[card_children] != 0)
    attachment("rider", owner[card_children[rider]], child_order[rider] + 1, ids=aux[card_children[rider]])

    prompts = kind == TokenKind.SELECT_PROMPT
    rows = np.flatnonzero(prompts)
    token("selection", rows, prompt[rows], (7, 8, 9, 10))
    hints = rows[aux[rows] != 0]
    attachment("hint", hints, prompt[hints] + 1, ids=aux[hints])
    children = children[prompts[owner[children]]]
    token("hint", children, prompt[owner[children]] + 8 * (local[children] + 1))
    if any(paths):
        path_frames = np.repeat(batch, list(map(len, paths)))
        positions = np.fromiter((i for path in paths for i in range(len(path))), dtype=np.int64)
        ids = np.fromiter((node for path in paths for node in path), dtype=np.int64)
        emit("path", path_frames, 5 * section + positions, ids,
             np.where(positions == 0, Context.CURRENT_PATH, Context.FUTURE_PATH), distance=positions)

    rows = np.concatenate(integers)
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    return rows[order], np.concatenate(numerics)[order]


def pack_combat_frames(observations: Sequence[Obs], paths: Sequence[tuple[int, ...]],
                       device: torch.device | str | None) -> tuple[StateTokens, Tensor, Tensor, Tensor, Tensor]:
    if len(observations) != len(paths):
        raise ValueError("Combat 观测与战略路径数量必须一致")
    if any(o.decision != DecisionKind.COMBAT and not (o.decision == DecisionKind.CARD_SELECT and o.in_combat)
           for o in observations):
        raise ValueError("Combat 观测需要战斗或战斗内选牌决策")

    batch = np.arange(len(observations), dtype=np.int64)
    lengths = np.asarray([len(o.tok_ints) for o in observations])
    starts = np.cumsum(lengths) - lengths
    action_counts = np.asarray([o.num_actions for o in observations])
    raw_actions = np.concatenate([o.cand_ints[:o.num_actions, :3] for o in observations])
    action_frames = np.repeat(batch, action_counts)
    if np.any(raw_actions[:, 1:3] >= lengths[action_frames, None]):
        raise KeyError("Combat 候选引用超出了当前帧")
    rows, numbers = _project(observations, paths, lengths, raw_actions, action_frames)
    frames, _, content, types, contexts, refs, owners, distances = rows.T
    counts = np.bincount(frames, minlength=len(batch))
    width = int(counts.max())
    token_rows = np.arange(len(rows)) - (np.cumsum(counts) - counts)[frames]
    flat = frames * width + token_rows
    tokens = np.zeros((3, len(batch), width), dtype=np.int64)
    valid = np.zeros((len(batch), width), dtype=np.bool_)
    tokens[:, frames, token_rows] = rows[:, 2:5].T
    valid[frames, token_rows] = True

    lookup = np.full(int(lengths.sum()), -1, dtype=np.int64)
    original = refs >= 0
    lookup[refs[original]] = token_rows[original]
    children = owners >= 0
    parents = lookup[owners[children]]
    if np.any(parents < 0):
        raise KeyError("Combat 实体引用了缺少的所属记录")
    relations = np.column_stack((frames[children], token_rows[children], parents))
    with_distance = distances >= 0

    candidates = np.full((3, len(batch), int(action_counts.max())), -1, dtype=np.int64)
    candidates[0].fill(0)
    mask = np.zeros(candidates.shape[1:], dtype=np.bool_)
    slots = np.arange(len(raw_actions)) - (np.cumsum(action_counts) - action_counts)[action_frames]
    refs = raw_actions[:, 1:3]
    present = refs >= 0
    mapped = lookup[(refs + starts[action_frames, None])[present]]
    if np.any(mapped < 0):
        raise KeyError("Combat 候选引用了缺少的实体记录")
    targets = np.full_like(refs, -1)
    targets[present] = mapped
    candidates[0, action_frames, slots] = raw_actions[:, 0]
    candidates[1:, action_frames, slots] = targets.T
    mask[action_frames, slots] = True

    kinds, first = np.unique(types, return_index=True)
    offsets, features = {}, {}
    for kind in kinds[np.argsort(first)]:
        name = _NAMES[kind - 1]
        columns = COMBAT_FIELDS[name]
        if columns:
            selected = types == kind
            offsets[name] = flat[selected]
            features[name] = numbers[selected, :columns]
    integer_fields = [*tokens, valid, relations, flat[with_distance], distances[with_distance],
                      *candidates, mask, *offsets.values()]
    integer_buffer = torch.from_numpy(np.concatenate([x.ravel() for x in integer_fields], dtype=np.int64)).to(device=device)
    views = [x.reshape(field.shape) for x, field in zip(integer_buffer.split([f.size for f in integer_fields]),
                                                       integer_fields, strict=True)]
    ids, kinds, contexts, valid, relations, positions, distances, action, source, target, mask, *row_offsets = views
    float_buffer = torch.from_numpy(np.concatenate([x.ravel() for x in features.values()])).to(device=device)
    floats = [x.reshape(field.shape) for x, field in zip(float_buffer.split([f.size for f in features.values()]),
                                                        features.values(), strict=True)]
    sparse = {name: (rows, values) for name, rows, values in zip(features, row_offsets, floats, strict=True)}
    state = StateTokens(ids, kinds, contexts, valid.bool(), relations, sparse, positions, distances, max(map(len, paths)))
    return state, action, source, target, mask.bool()


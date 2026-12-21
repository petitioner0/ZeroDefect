"""Per-update CPU cache of public observations, never model outputs or gradients."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch

from sts2env import Obs
from .entity_models import CombatBatch, ResourceBatch, collate_entity_observations
from .map_gnn import MapTokens
from .policy_tokens import StateTokens


def _spans(lengths):
    return np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))


def _select(spans, indices):
    """Map shuffled episode-step indices to contiguous rows, without padding."""
    starts = spans[indices]
    sizes = spans[indices + 1] - starts
    batch = np.repeat(np.arange(len(indices)), sizes)
    local = np.arange(len(batch)) - _spans(sizes)[batch]
    return batch, local, starts[batch] + local, int(sizes.max())


class PPOInputCache:
    """Pack frames once in bounded chunks, restoring each minibatch's exact widths.

    Token/candidate references remain local to one frame. Sparse numeric columns
    store offsets into the concatenated unpadded tokens and are remapped when
    gathered. Map topology and token destinations remain available for each epoch.
    """

    def __init__(self, observations: Sequence[Obs]):
        states, actions, biases, relations = [], [], [], []
        lengths, counts = [], []
        numbers = defaultdict(list)
        maps = []
        offset = 0
        for start in range(0, len(observations), 256):
            batch = collate_entity_observations(observations[start:start + 256], device="cpu")
            state = batch.state
            valid = state.valid.numpy()
            mask = batch.candidate_mask.numpy()
            sizes = valid.sum(1)
            lengths.extend(sizes)
            counts.extend(mask.sum(1))
            states.append(np.stack([x.numpy()[valid] for x in
                                    (state.content_ids, state.type_ids, state.context_ids)], axis=1))
            action = np.stack([x.numpy()[mask] for x in (batch.action_kind, batch.source, batch.target)], axis=1)
            if isinstance(batch, ResourceBatch):
                extra = np.full((*mask.shape, 2), -1, dtype=np.int64)
                extra.reshape(-1, 2)[batch.alternative_rows.numpy(), 0] = batch.alternative_ids.numpy()
                extra.reshape(-1, 2)[batch.tool_rows.numpy(), 1] = batch.tool_ids.numpy()
                action = np.column_stack((action, extra[mask]))
                biases.append(batch.initial_logit_features.numpy()[mask])
                maps.extend(batch.maps.frames)
            actions.append(action)
            edges = state.relations.numpy().copy()
            edges[:, 0] += start
            relations.append(edges)
            starts = _spans(sizes)[:-1] + offset
            for name, (rows, values) in state.numbers.items():
                frame, local = np.divmod(rows.numpy(), valid.shape[1])
                numbers[name].append((starts[frame] + local, values.numpy().copy()))
            offset += len(states[-1])

        self.maps = tuple(maps)
        self.tokens = np.concatenate(states)
        self.actions = np.concatenate(actions)
        self.biases = np.concatenate(biases) if biases else None
        self.token_spans = _spans(lengths)
        self.action_spans = _spans(counts)
        self.edges = np.concatenate(relations)
        self.edge_spans = _spans(np.bincount(self.edges[:, 0], minlength=len(observations)))
        self.numbers = {}
        for name, parts in numbers.items():
            rows, values = map(np.concatenate, zip(*parts))
            self.numbers[name] = (np.searchsorted(rows, self.token_spans), rows, values)

    def gather(self, indices: np.ndarray, device: torch.device):
        b, col, rows, width = _select(self.token_spans, indices)
        tokens = np.zeros((4, len(indices), width), dtype=np.int64)
        tokens[:3, b, col] = self.tokens[rows].T
        tokens[3, b, col] = 1
        frames, _, rows, _ = _select(self.edge_spans, indices)
        edges = self.edges[rows]
        edges[:, 0] = frames
        offsets, features = {}, {}
        for name, (spans, locations, values) in self.numbers.items():
            frames, _, rows, _ = _select(spans, indices)
            if rows.size:
                offsets[name] = frames * width + (locations[rows] - self.token_spans[indices[frames]])
                features[name] = values[rows]

        b, col, rows, count = _select(self.action_spans, indices)
        actions = np.zeros((4, len(indices), count), dtype=np.int64)
        actions[1:3].fill(-1)
        selected = self.actions[rows]
        actions[:3, b, col] = selected[:, :3].T
        actions[3, b, col] = 1
        extra = []
        if self.biases is not None:
            for ids in selected[:, 3:].T:
                present = ids >= 0
                extra.extend((b[present] * count + col[present], ids[present]))
            bias = np.zeros((len(indices), count, 2), dtype=np.float32)
            bias[b, col] = self.biases[rows]
            features["bias"] = bias

        # Match first-occurrence order even when the permutation changes.
        names = sorted(offsets, key=lambda k: offsets[k][0])
        fields = [tokens, edges, actions, *extra, *(offsets[k] for k in names)]
        integers = torch.from_numpy(np.concatenate([x.ravel() for x in fields])).to(device)
        views = [v.view(x.shape) for v, x in zip(integers.split([x.size for x in fields]), fields, strict=True)]
        floats = torch.from_numpy(np.concatenate([x.ravel() for x in features.values()])).to(device)
        parts = floats.split([x.size for x in features.values()])
        data = {k: t.view(features[k].shape) for k, t in zip(features, parts, strict=True)}
        ids, kinds, contexts, valid = views[0].unbind()
        sparse = {k: (v, data[k]) for k, v in zip(names, views[3 + len(extra):], strict=True)}
        state = StateTokens(ids, kinds, contexts, valid.bool(), views[1], sparse)
        kind, source, target, mask = views[2].unbind()
        if self.biases is None:
            return CombatBatch(state, kind, source, target, mask.bool())
        maps = MapTokens.pack((self.maps[i] for i in indices), width, device)
        return ResourceBatch(state, kind, source, target, mask.bool(), *views[3:7], data["bias"], maps)

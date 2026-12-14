"""Supervised Map training on a single rollout or a fresh offline collection."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
import pickle
from tempfile import TemporaryFile
import zlib

import torch
import torch.nn.functional as F

from .map_policy import HEADS, MapPlan, MapState
from .precision import network_precision


@dataclass(frozen=True)
class MapTrainingConfig:
    learning_rate: float = 1e-4
    batch_size: int = 64
    offline_episodes: int = 5000
    offline_epochs: int = 1
    offline_after_snapshot: bool = True
    max_grad_norm: float = 1.
    frozen: bool = False
    move_discount: float = 1.  # only for folding a physical move into other roles' returns

    def __post_init__(self):
        if not all(type(n) is int and n > 0 for n in (self.batch_size, self.offline_episodes, self.offline_epochs)):
            raise ValueError("Map batch size, offline episodes and epochs must be positive integers")
        if not all(isfinite(x) and x > 0 for x in (self.learning_rate, self.max_grad_norm)):
            raise ValueError("Invalid Map optimizer settings")
        if not 0 <= self.move_discount <= 1:
            raise ValueError("Invalid map move discount")


def targets(act: int, final_act: int, victory: bool):
    return (final_act >= 1 or victory, final_act >= 2 or victory, victory), (act == 0, act <= 1, True)


@dataclass(frozen=True, slots=True)
class MapSample:
    state: MapState
    path: tuple[int, ...]
    executed_node: int | None
    version: int
    final_floor: int
    final_act: int
    victory: bool

    @classmethod
    def adopted(cls, plan: MapPlan, final):
        return cls(plan.state, plan.path.node_ids, plan.executed_node, plan.version,
                   final.floor, final.act, final.victory)

    @property
    def supervision(self):
        return targets(self.state.act, self.final_act, self.victory)


class OfflinePlans(Sequence[MapSample]):
    """Random access to just this evaluation's plans, discarded on closing the private temporary file."""

    def __init__(self, version: int, directory):
        self.version = version
        self._file = TemporaryFile(dir=directory)
        self._offsets = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._file.close()

    def add_episode(self, episode, index: int):
        for row in adopted_samples(episode):
            if row.version != self.version:
                raise ValueError("离线采样混入不同 Map 版本")
            # These records never come from a checkpoint or an external file.
            start = self._file.tell()
            self._file.write(zlib.compress(pickle.dumps(row, protocol=5), level=1))
            self._offsets.append((index, start, self._file.tell() - start))

    def order_by_seed(self):
        # Restore request order before shuffling, independent of when each slot finished.
        self._offsets.sort()

    def __len__(self):
        return len(self._offsets)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        _, start, length = self._offsets[index]
        self._file.seek(start)
        return pickle.loads(zlib.decompress(self._file.read(length)))


def adopted_samples(episode):
    final = episode.final_observation
    if episode.termination != "game_over" or final is None or not final.done or final.stuck:
        return ()
    return tuple(MapSample.adopted(plan, final) for plan in episode.map_plans)


@dataclass(frozen=True)
class MapStats:
    collected: int = 0
    ancient: int = 0
    samples: int = 0
    updates: int = 0
    loss: float | None = None
    head_loss: dict = field(default_factory=dict)
    head_samples: dict = field(default_factory=dict)
    gradient_norm: float | None = None


@torch.enable_grad()
def train_map(model, optimizer, rng, rows: Sequence[MapSample], config: MapTrainingConfig, *,
              bf16: bool, epochs: int = 1, curve=None) -> MapStats:
    """Shuffle without replacement. Consume every adopted decision, including a short last batch."""
    if config.frozen or not rows:
        return MapStats()
    model.train()
    device = next(model.parameters()).device
    totals = torch.zeros(2 * len(HEADS) + 2, device=device)
    updates = ancient = 0
    for epoch in range(epochs):
        indices = rng.permutation(len(rows))
        for start in range(0, len(indices), config.batch_size):
            batch = [rows[i] for i in indices[start:start + config.batch_size]]
            if epoch == 0:
                ancient += sum(r.state.ancient for r in batch)
            labels, mask = zip(*(r.supervision for r in batch))
            with network_precision(device, bf16):
                logits = model([r.state for r in batch], [r.path for r in batch])
            loss, sums, counts = masked_bce(logits, torch.tensor(labels, device=device),
                                            torch.tensor(mask, device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # A masked-out head must not move due to stored Adam momentum.
            for name, active in zip(HEADS, zip(*mask)):
                if not any(active):
                    model.path_transformer.heads[name].zero_grad(set_to_none=True)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.cat((sums.detach(), counts, loss.detach()[None] * len(batch), norm[None]))
            updates += 1
            if curve is not None:
                seen = epoch * len(rows) + start + len(batch)
                final = seen == len(rows) * epochs
                if updates % curve.interval == 0 or final:
                    curve.record(seen, updates, totals.tolist(), final=final)

    samples = len(rows) * epochs
    values = totals.tolist()
    counts = dict(zip(HEADS, map(int, values[len(HEADS):-2]), strict=True))
    losses = {h: values[i] / counts[h] if counts[h] else None for i, h in enumerate(HEADS)}
    return MapStats(len(rows), ancient, samples, updates, values[-2]/samples, losses, counts, values[-1]/updates)


def masked_bce(logits, labels, mask):
    """Normalize each head by its valid examples. Never train on already cleared Acts."""
    errors = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction="none")
    sums = errors.masked_fill(~mask, 0.).sum(0)
    counts = mask.sum(0)
    loss = (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    return loss, sums, counts

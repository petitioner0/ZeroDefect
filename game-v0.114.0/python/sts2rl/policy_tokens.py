"""Pack variable-length policy tokens and run masked entity attention."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .policy_observation import CONTEXT_COUNT, Context, Entity


@dataclass(frozen=True)
class EntityEncoderConfig:
    vocab_size: int
    hidden_size: int
    transformer_layers: int
    attention_heads: int
    ffn_dimension: int
    pre_layer_norm: bool
    dropout: float


@dataclass(frozen=True)
class StrategicPath:
    node_type_ids: Tensor
    valid_mask: Tensor


@dataclass(frozen=True)
class StateTokens:
    content_ids: Tensor
    type_ids: Tensor
    context_ids: Tensor
    valid: Tensor
    relations: Tensor  # [edges, 3]: batch row, child, owner
    numbers: dict[str, tuple[Tensor, Tensor]]  # flat token offsets and exact numeric columns
    position_rows: Tensor
    distances: Tensor
    path_length: int


def pack_states(
    rows: Sequence[Sequence[Entity]], fields: Mapping[str, int], device: torch.device | str | None,
) -> tuple[StateTokens, list[dict[int, int]]]:
    if not rows:
        raise ValueError("至少需要一个观测")
    width = max(map(len, rows))
    types = {name: i for i, name in enumerate(fields, 1)}
    ids, kinds, contexts, valid, relations, paths, distances, refs = [], [], [], [], [], [], [], []
    values = defaultdict(list)
    offsets = defaultdict(list)
    for b, row in enumerate(rows):
        refs.append({entity.ref: i for i, entity in enumerate(row) if entity.ref >= 0})
        size = len(row)
        ids.append([token.content_id for token in row] + [0] * (width - size))
        kinds.append([types[token.kind] for token in row] + [0] * (width - size))
        contexts.append([token.context for token in row] + [0] * (width - size))
        valid.append([True] * size + [False] * (width - size))
        for i, token in enumerate(row):
            if token.owner >= 0:
                relations.append((b, i, refs[-1][token.owner]))
            n_columns = fields[token.kind]
            if len(token.numbers) != n_columns:
                raise ValueError(f"{token.kind} 需要 {n_columns} 个数值字段")
            if n_columns:
                offsets[token.kind].append(b * width + i)
                values[token.kind].append(token.numbers)
            if token.distance is not None:
                paths.append(b * width + i)
                distances.append(token.distance)

    # Keep only two host-to-device copies regardless of the number of token kinds.
    # Numeric and positional indices are relative to this batch's padded width.
    shape = (len(rows), width)
    dense = torch.tensor([ids, kinds, contexts, valid], dtype=torch.long)
    edge = torch.tensor(relations, dtype=torch.long).reshape(-1, 3)
    sparse = [torch.tensor(x, dtype=torch.long) for x in (paths, distances, *offsets.values())]
    parts = [dense, edge, *sparse]
    integers = torch.cat([t.flatten() for t in parts]).to(device=device)
    chunks = integers.split([t.numel() for t in parts])
    content, types, context, mask = chunks[0].view(4, *shape).unbind()
    sizes = [len(v) * fields[k] for k, v in values.items()]
    floats = torch.tensor([x for group in values.values() for row in group for x in row],
                          dtype=torch.float32, device=device)
    numbers = {name: (idx, data.view(-1, fields[name]))
               for name, idx, data in zip(values, chunks[4:], floats.split(sizes), strict=True)}
    return StateTokens(content, types, context, mask.bool(), chunks[1].view(-1, 3), numbers,
                       chunks[2], chunks[3], max(distances, default=-1) + 1), refs


# These columns are flags or exact public coordinates, not scalar magnitudes.
_UNSCALED = {
    "creature": (2, 4, 5, 6), "orb": (0,), "known_draw": (0,), "card_combat": (1, 3, 5, 6, 7, 10),
    "enchantment": (1,), "relic": (0, 1, 2, 3), "selection": (3,), "event_option": (0, 1),
    "cell": (0, 1), "node": (0, 1, 2, 3),
}


class _EntityAttention(nn.TransformerEncoderLayer):
    def forward(self, src: Tensor, src_mask: Tensor | None = None,
                src_key_padding_mask: Tensor | None = None) -> Tensor:
        if src_mask is None:
            return super().forward(src, src_key_padding_mask=src_key_padding_mask)
        # The fused eval layer treats nonzero entries as blocked positions.
        # Use the same additive attention path during inference and training.
        if self.norm_first:
            src = src + self._sa_block(self.norm1(src), src_mask, src_key_padding_mask)
            return src + self._ff_block(self.norm2(src))
        src = self.norm1(src + self._sa_block(src, src_mask, src_key_padding_mask))
        return self.norm2(src + self._ff_block(src))


class TokenEncoder(nn.Module):
    """Transformer block shared as code. Each instance owns a role's embeddings."""

    def __init__(self, config: EntityEncoderConfig, fields: Mapping[str, int], *,
                 path_length: int = 0, combat_cards: bool = False) -> None:
        super().__init__()
        d = config.hidden_size
        self.heads = config.attention_heads
        self.content_embedding = nn.Embedding(config.vocab_size, d, padding_idx=0)
        self.types = {name: i for i, name in enumerate(fields, 1)}
        self.type_embedding = nn.Embedding(len(fields) + 1, d, padding_idx=0)
        self.context_embedding = nn.Embedding(CONTEXT_COUNT, d)
        self.projections = nn.ModuleDict({name: nn.Linear(width, d, bias=False)
                                          for name, width in fields.items() if width})
        for name, width in fields.items():
            if width:
                key = "card_combat" if combat_cards and name == "card" else name
                self.register_buffer(f"raw_{name}", torch.tensor([i in _UNSCALED.get(key, ()) for i in range(width)]),
                                     persistent=False)
        self.owner_bias = nn.Parameter(torch.ones(2))
        self.path_positions = nn.Embedding(path_length, d) if path_length else None
        self.layers = nn.ModuleList(
            _EntityAttention(d, config.attention_heads, config.ffn_dimension, config.dropout,
                             activation="gelu", batch_first=True, norm_first=config.pre_layer_norm)
            for _ in range(config.transformer_layers)
        )
        self.norm = nn.LayerNorm(d)

    def _path_vectors(self, content: Tensor, distances: Tensor) -> Tensor:
        if self.path_positions is None:
            raise ValueError("当前 Encoder 没有战略路径输入")
        ctx = torch.where(distances == 0, Context.CURRENT_PATH, Context.FUTURE_PATH)
        kind = self.type_embedding.weight[self.types["path"]]
        return self.content_embedding(content) + kind + self.context_embedding(ctx) + self.path_positions(distances)

    def forward(self, batch: StateTokens, path: StrategicPath | None = None, *,
                extra_rows: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        tokens = (self.content_embedding(batch.content_ids) + self.type_embedding(batch.type_ids)
                  + self.context_embedding(batch.context_ids))
        size, width, depth = tokens.shape
        updates = tokens.new_zeros((size * width, depth))
        for name, (indices, numbers) in batch.numbers.items():
            scaled = torch.where(getattr(self, f"raw_{name}"), numbers, numbers.sign() * numbers.abs().log1p())
            updates.index_add_(0, indices, self.projections[name](scaled).to(tokens.dtype))
        if extra_rows is not None:
            indices, vectors = extra_rows
            updates.index_add_(0, indices, vectors.to(tokens.dtype))
        if batch.path_length:
            if batch.path_length > self.path_positions.num_embeddings:
                raise ValueError(f"完整路径超出战略路径上限 {self.path_positions.num_embeddings}")
            updates.index_add_(0, batch.position_rows, self.path_positions(batch.distances))
        tokens = tokens + updates.reshape_as(tokens)
        valid = batch.valid

        # Replay supplies the sampled path separately from the engine frame.
        if path is not None and path.node_type_ids.shape[1]:
            ids, mask = path.node_type_ids, path.valid_mask
            if ids.shape != mask.shape or ids.shape[0] != size or ids.shape[1] > self.path_positions.num_embeddings:
                raise ValueError("战略路径张量形状超出模型配置")
            distance = torch.arange(ids.shape[1], device=ids.device)[None, :].expand_as(ids)
            tokens = torch.cat((tokens, self._path_vectors(ids.masked_fill(~mask, 0), distance)), dim=1)
            valid = torch.cat((valid, mask), dim=1)

        if batch.relations.numel():
            b, child, owner = batch.relations.unbind(1)
            width = valid.shape[1]
            bias = tokens.new_zeros((size, width, width))
            bias[b, child, owner] = self.owner_bias[0].to(bias.dtype)
            bias[b, owner, child] = self.owner_bias[1].to(bias.dtype)
            bias = bias.masked_fill(~valid[:, None, :], -torch.inf).repeat_interleave(self.heads, dim=0)
            for layer in self.layers:
                tokens = layer(tokens, src_mask=bias)
        else:
            for layer in self.layers:
                tokens = layer(tokens, src_key_padding_mask=~valid)
        encoded = self.norm(tokens).masked_fill(~valid[:, :, None], 0)
        return encoded, encoded[:, 0]

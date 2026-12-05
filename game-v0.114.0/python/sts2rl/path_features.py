"""Encode complete candidate paths from node types and relative positions."""

import math

import torch
from torch import Tensor, nn


def relative_position_weights(length: int, width: int) -> Tensor:
    positions = torch.arange(1, length + 1, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10_000) * torch.arange(0, width, 2, dtype=torch.float32) / width)
    angles = positions[:, None] * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width].contiguous()


def add_candidate_paths(candidates: Tensor, rows: Tensor | None, ids: Tensor | None,
                        content: nn.Embedding, positions: Tensor) -> Tensor:
    if ids is None:
        return candidates
    length = ids.shape[-1]
    if length > len(positions):
        raise ValueError(f"地图路径长度 {length} 超出模型战略路径上限 {len(positions)}")
    relative = positions[:length]
    # Position-dependent weights distinguish permutations of the same node types.
    tokens = (content(ids) * relative).masked_fill((ids == 0).unsqueeze(-1), 0)
    features = tokens.sum(dim=-2)
    return candidates.index_add(0, rows, features.to(candidates.dtype))

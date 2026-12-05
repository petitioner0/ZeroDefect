"""PPO and GAE primitives shared by the AlphaDefect and routed learners."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def gae(values: np.ndarray, rewards: np.ndarray, gamma: float | np.ndarray, lam: float | np.ndarray,
        cut: np.ndarray | None = None, boot: float = 0.0, nv: np.ndarray | None = None, luck: list | None = None,
        *, terminated: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """单条轨迹或整局的一段。boot 为段后状态的价值，真实终局为 0。
    cut 和 nv 用于原 AlphaDefect 的强制探索与运气校正。
    """
    n = len(values)
    discounts = np.broadcast_to(gamma, (n,))
    if terminated is not None:
        discounts = np.where(terminated, 0.0, discounts)
    trace = discounts * lam
    next_v = np.append(values[1:], boot)
    if nv is not None and len(nv) == n and (m := np.isfinite(nv)).any():
        if luck is not None:
            lk = next_v[m] - nv[m]
            d0 = rewards[m] + discounts[m] * next_v[m] - values[m]
            luck[0] += int(m.sum()); luck[1] += float(lk.sum()); luck[2] += float((lk * lk).sum())
            luck[3] += float((d0 * d0).sum()); luck[4] += float(((d0 - discounts[m] * lk) ** 2).sum())
        next_v = np.where(m, nv, next_v)
    delta = rewards + discounts * next_v - values
    adv = np.zeros(n, np.float32)
    acc = 0.0
    for i in range(n - 1, -1, -1):
        acc = delta[i] + trace[i] * acc
        adv[i] = acc
        if cut is not None and cut[i]:
            acc = 0.0
    return adv, adv + values


def clipped_policy_loss(ratio: Tensor, advantage: Tensor, clip: float, weights: Tensor | None = None) -> Tensor:
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -objective.mean() if weights is None else -(weights * objective).sum() / weights.sum()

"""Ragged 批次的二进制序列化，供单策略观测兼容测试。"""
from __future__ import annotations

import struct

import numpy as np

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV

from .features import Ragged

_REQ = struct.Struct("<IIII")


def encode_ragged(r: Ragged, with_priv: bool = False) -> list:
    """按协议顺序返回头部和数组片段。"""
    N, ST, SC = len(r), len(r.tok_ints), len(r.cand_ints)
    h = r.header
    if h.shape[1] < HEADER_INTS:
        h = np.pad(h, ((0, 0), (0, HEADER_INTS - h.shape[1])))
    cf = r.cand_feats if r.cand_feats.shape[1] >= CAND_FEATS else np.pad(r.cand_feats, ((0, 0), (0, CAND_FEATS - r.cand_feats.shape[1])))
    flags = int(with_priv) | (2 if r.path_types is not None else 0)
    parts = [_REQ.pack(N, ST, SC, flags), r.modes().astype(np.int32), h.astype(np.int32),
             np.diff(r.tok_off).astype(np.int32), np.diff(r.cand_off).astype(np.int32),
             r.tok_ints.astype(np.int32), r.tok_feats.astype(np.float32)]
    if with_priv:
        parts.append(r.tok_priv.astype(np.float32))
    parts += [r.cand_ints.astype(np.int32), cf.astype(np.float32)]
    if r.path_types is not None:
        parts += [struct.pack("<I", r.path_types.shape[1]), r.path_types.astype(np.int32)]
    return parts


def decode_ragged(buf) -> Ragged:
    N, ST, SC, flags = _REQ.unpack_from(buf, 0)
    off = _REQ.size

    def take(dtype, count, shape):
        nonlocal off
        a = np.frombuffer(buf, dtype=dtype, count=count, offset=off).reshape(shape)
        off += a.nbytes
        return a

    modes = take(np.int32, N, (N,))
    header = take(np.int32, N * HEADER_INTS, (N, HEADER_INTS))
    tn = take(np.int32, N, (N,)); cn = take(np.int32, N, (N,))
    ti = take(np.int32, ST * TOK_INTS, (ST, TOK_INTS))
    tf = take(np.float32, ST * TOK_FEATS, (ST, TOK_FEATS))
    tp = take(np.float32, ST * TOK_PRIV, (ST, TOK_PRIV)) if flags & 1 else np.zeros((ST, TOK_PRIV), np.float32)
    ci = take(np.int32, SC * CAND_INTS, (SC, CAND_INTS))
    cf = take(np.float32, SC * CAND_FEATS, (SC, CAND_FEATS))
    r = Ragged(header, ti, tf, tp, np.concatenate([[0], np.cumsum(tn)]).astype(np.int64), ci, cf,
               np.concatenate([[0], np.cumsum(cn)]).astype(np.int64))
    r.mode = modes.astype(np.int64)
    if flags & 2:
        width = int(take(np.int32, 1, (1,))[0])
        r.path_types = take(np.int32, SC * width, (SC, width))
    return r

"""Autocast model arithmetic; callers compute policy ratios and losses in FP32."""
from contextlib import contextmanager

import torch


@contextmanager
def network_precision(device: torch.device, bf16: bool):
    # The eval Transformer fast path can bypass CPU autocast's dtype dispatch.
    disable_fastpath = bf16 and device.type == "cpu" and torch.backends.mha.get_fastpath_enabled()
    if disable_fastpath:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            yield
    finally:
        if disable_fastpath:
            torch.backends.mha.set_fastpath_enabled(True)

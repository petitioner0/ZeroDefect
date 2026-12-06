"""CUDA graph replay for fixed-shape Map path encoder batches."""
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class _Entry:
    graph: torch.cuda.CUDAGraph
    inputs: tuple[Tensor, ...]
    output: Tensor


class MapScoreGraphs:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.entries: dict[tuple, _Entry] = {}
        self._seen: Counter = Counter()
        self._stream = torch.cuda.Stream(device=device)
        self.hits = 0

    def run(self, encode: Callable[[tuple[Tensor, ...]], Tensor], inputs: tuple[Tensor, ...]) -> Tensor:
        autocast = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        key = (autocast, torch.is_inference_mode_enabled(), tuple((x.shape, x.dtype) for x in inputs))
        entry = self.entries.get(key)
        if entry is not None:
            with torch.cuda.device(self.device):
                for static, live in zip(entry.inputs, inputs, strict=True):
                    static.copy_(live)
                entry.graph.replay()
            self.hits += 1
            return entry.output

        # Warm uncommon shapes eagerly and limit graph-private allocations per policy snapshot.
        if len(self.entries) >= 128:
            return encode(inputs)
        self._seen[key] += 1
        if self._seen[key] < 3:
            return encode(inputs)

        static_inputs = tuple(x.contiguous().clone() for x in inputs)
        # Capture autocast conversions in the graph instead of retaining temporary cast weights.
        with torch.cuda.device(self.device), torch.autocast("cuda", dtype=autocast,
                                                             enabled=autocast is not None, cache_enabled=False):
            stream = torch.cuda.current_stream()
            self._stream.wait_stream(stream)
            with torch.cuda.stream(self._stream):
                encode(static_inputs)
            stream.wait_stream(self._stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._stream):
                output = encode(static_inputs)
            graph.replay()
        self.entries[key] = _Entry(graph, static_inputs, output)
        return output

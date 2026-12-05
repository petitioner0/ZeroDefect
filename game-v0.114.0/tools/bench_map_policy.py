"""Measure the standalone map policy on real Act maps."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

tools_dir = Path(__file__).resolve().parent
sys.path[:0] = [str(tools_dir.parent / "python"), str(tools_dir)]

from bench_map_paths import request, walk_act
from sts2env import VecEnv
from sts2env.protocol import FORMAT_VERSION
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel


def summary(values):
    return "/".join(f"{value:.3f}" for value in (np.min(values), *np.percentile(values, (50, 95)), np.max(values)))


def report(label, records):
    lengths, candidates, local_paths, elapsed = zip(*records)
    print(f"{label}: frames={len(records)}, virtual_steps={sum(lengths)}, "
          f"peak_choices_per_frame_min/p50/p95/max={summary(candidates)}, "
          f"peak_local_paths_per_frame_min/p50/p95/max={summary(local_paths)}, "
          f"plan_length_min/p50/p95/max={summary(lengths)}, "
          f"plan_ms_min/p50/p95/max={summary(elapsed)}, mean_ms={np.mean(elapsed):.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-per-act", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lookahead-depth", type=int, default=4)
    parser.add_argument("--winged-boots", action="store_true")
    args = parser.parse_args()
    if min(args.runs_per_act, args.threads, args.lookahead_depth) < 1:
        parser.error("局数、线程数和前瞻深度必须为正数")
    torch.manual_seed(17)
    torch.set_num_threads(args.threads)

    with VecEnv(1) as env:
        model = MapPolicyModel(env.envs[0].entity_vocabulary(), MapPolicyConfig(lookahead_depth=args.lookahead_depth)).eval()
        print(f"torch={torch.__version__}, threads={torch.get_num_threads()}, "
              f"params={sum(p.numel() for p in model.parameters())}", flush=True)
        for name, module in model.named_children():
            print(f"  {name}: {sum(p.numel() for p in module.parameters())}", flush=True)
        records = []
        warmed = False

        @torch.inference_mode()
        def measure(obs):
            nonlocal warmed
            assert obs.map_paths is None
            if not warmed:
                model.plan([obs])
                warmed = True
            start = perf_counter()
            plan, = model.plan([obs], parameter_version=0)
            elapsed = (perf_counter() - start) * 1000
            decisions = [selection.decision for selection in plan.selections]
            records.append((len(decisions), max(len(d.choices) for d in decisions),
                            max(sum(len(d.graph.lookahead(c, args.lookahead_depth)) for c in d.choices)
                                for d in decisions), elapsed))
            return plan.path.next_node_id

        for ascension in (0, 10):
            request(env, op="reset", mode="run", character="DEFECT", ascension=ascension, seed="ZDMAPSTART")
            player = env.envs[0].player()["snapshot"]
            for act in range(3):
                for i in range(args.runs_per_act):
                    seed = f"ZDMAP{ascension}{act}{i:04d}"
                    for _ in walk_act(env, ascension, seed, act, player, observe_map=measure, obs_format=FORMAT_VERSION):
                        pass
        report("A0/A10", records)
        if args.winged_boots:
            records.clear()
            saved = json.loads(player)
            saved["relics"].append({"id": "RELIC.WINGED_BOOTS", "floor_added_to_deck": 1})
            for _ in walk_act(env, 10, "ZDBOOTS", 1, json.dumps(saved), boots=True, observe_map=measure, obs_format=FORMAT_VERSION):
                pass
            report("A10 Winged Boots", records)


if __name__ == "__main__":
    main()

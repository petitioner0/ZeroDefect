"""Short CPU or CUDA rollout benchmark with a fixed game and policy seed tape."""
import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import VecEnv
from sts2rl.entity_models import CombatModel, EntityModelConfig, ResourceModel
from sts2rl.map_policy import MapPolicyConfig, MapPolicyModel
from sts2rl.routed_rollout import PolicyVersions, RolloutOptions, RolloutPolicies, RoutedRolloutCollector, policy_sampling_seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--wait-ms", type=float, nargs="+", default=[0.0, 0.25, 1.0])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--engine-timing", action="store_true")
    args = parser.parse_args()
    if args.envs < 1:
        parser.error("--envs must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(71)
    if args.engine_timing:
        os.environ["STS2_TIMING"] = "1"
    requests = [{"mode": "run", "character": "DEFECT", "ascension": 0, "seed": seed}
                for seed in ("ZDGRP", "ZDSMOKE") for _ in range(4)]
    policy_seeds = policy_sampling_seeds(4, 66) + policy_sampling_seeds(4, 67)
    with TemporaryFile() as diagnostics:
        with VecEnv(args.envs, log=diagnostics, compact=True) as env:
            vocab = env.envs[0].entity_vocabulary()
            entity = EntityModelConfig(len(vocab), 16, 1, 4, 32, True, 0., 16, 16, 32)
            mapping = MapPolicyConfig(state_hidden_size=16, state_layers=1, state_ffn_dimension=32,
                                      path_hidden_size=16, path_layers=1, path_ffn_dimension=32,
                                      gnn_hidden_size=8, policy_hidden_size=16, critic_hidden_size=16)
            policies = RolloutPolicies(CombatModel(entity), ResourceModel(entity), MapPolicyModel(vocab, mapping),
                                       PolicyVersions(0, 0, 0), device=args.device)
            for wait in args.wait_ms:
                collector = RoutedRolloutCollector(env, RolloutOptions(wait, args.batch_size, args.bf16))
                rollout = collector.collect(requests, policies, policy_seeds=policy_seeds)
                if any(episode.termination != "game_over" for episode in rollout.episodes):
                    raise RuntimeError("Benchmark did not produce eight complete games")
                profile = collector.profile
                print(json.dumps({"wait_ms": wait, "envs": args.envs, "bf16": args.bf16, "device": args.device,
                                  "steps_per_second": profile.interactions / profile.seconds,
                                  "mean_inference_batch": {k: n / profile.batch_counts[k] for k, n in profile.batch_rows.items()},
                                  **asdict(profile)}), flush=True)
        if args.engine_timing:
            diagnostics.seek(0)
            for line in diagnostics.read().decode("utf-8", errors="replace").splitlines():
                if line.startswith("[timing]"):
                    print(line)


if __name__ == "__main__":
    main()

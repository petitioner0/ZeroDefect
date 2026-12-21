"""Migrate a three-policy checkpoint to Combat g1 and a fresh Resource g3."""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2rl.entity_models import CombatModel, ResourceModel
from sts2rl.plateau import PlateauState
from sts2rl.routed_checkpoint import resolve_checkpoints
from sts2rl.routed_experiment import ExperimentConfig, _atomic_write
from sts2rl.routed_trainer import RoutedPPOTrainer


def _retained_tensor(name, source, target):
    if source.shape == target.shape:
        return source
    if name == "encoder.type_embedding.weight" and source.shape == (target.shape[0] + 1, *target.shape[1:]):
        # The schema 3 Combat token order ends in the now removed path type.
        return source[:-1].clone()
    raise ValueError(f"Incompatible Combat parameter {name}: {source.shape} -> {target.shape}")


def _combat_state(source: dict, combat: CombatModel, new_optimizer: dict) -> tuple[dict, dict]:
    weights = source["models"]["combat"]
    names = dict(combat.named_parameters())
    removed = {"encoder.path_positions.weight"}
    if not names.keys() <= weights.keys() <= names.keys() | removed:
        raise ValueError("The source does not have the expected schema 3 Combat parameter layout")
    copied = {name: _retained_tensor(name, weights[name], parameter) for name, parameter in names.items()}
    old_optimizer = source["optimizers"]["combat"]
    if len(old_optimizer["param_groups"]) != 1:
        raise ValueError("Expected one Adam parameter group in the source")
    old_group, = old_optimizer["param_groups"]
    new_group, = new_optimizer["param_groups"]
    # Schema 3 creates Adam from model.parameters(), and Combat has no persistent buffers.
    ordered_names = old_group.get("param_names", list(weights))
    if set(ordered_names) != set(weights) or len(ordered_names) != len(weights):
        raise ValueError("Invalid Combat Adam parameter names")
    old_ids = dict(zip(ordered_names, old_group["params"], strict=True))
    new_ids = dict(zip(names, new_group["params"], strict=True))
    slots = {}
    for name, index in new_ids.items():
        previous = old_optimizer["state"].get(old_ids[name])
        if previous is None:
            continue
        slots[index] = {
            key: _retained_tensor(name, value, names[name]) if key.startswith("exp_avg") or key == "max_exp_avg_sq"
            else value
            for key, value in previous.items()
        }
    group = {key: value for key, value in old_group.items() if key not in {"params", "param_names"}}
    return copied, {"state": slots, "param_groups": [group | {"params": new_group["params"]}]}


def migrate(source_path: Path, output: Path, *, seed: int = 175) -> None:
    source_path, output = source_path.resolve(), output.resolve()
    if source_path == output or output.exists():
        raise ValueError("Choose a new destination for the dual-model checkpoint")
    with source_path.open("rb") as file:
        source = torch.load(file, weights_only=True, map_location="cpu")
        file.seek(0)
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if source.get("checkpoint_schema") != 3:
        raise ValueError("The source must be a schema 3 three-policy checkpoint")
    raw = source["experiment_config"]
    combat_settings = dict(source["model_configs"]["combat"])
    combat_settings.setdefault("extended_observation", False)
    for key in ("strategic_path_length", "strategic_path_conditioning"):
        combat_settings.pop(key, None)
    runtime = {k: v for k, v in raw["runtime"].items()
               if k not in {"map_rollout_device", "map_cuda_graphs", "checkpoint_every"}}
    config = ExperimentConfig.from_dict({
        **{k: v for k, v in raw.items() if k not in {"models", "map_training", "runtime"}},
        "models": {"combat": combat_settings}, "runtime": runtime,
    })
    paths = resolve_checkpoints(config.checkpoint, directory=output.parent, output=output, resume=None)
    config = replace(config, checkpoint=paths)
    torch.set_num_threads(config.runtime.threads)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        combat, resource = CombatModel(config.models.combat), ResourceModel(config.models.resource)
        trainer = RoutedPPOTrainer(combat, resource, config=config.ppo, seed=seed)
        state = trainer.state_dict()
    weights, optimizer = _combat_state(source, combat, state["optimizers"]["combat"])
    state["models"]["combat"] = weights
    state["optimizers"]["combat"] = optimizer
    state["optimizer_steps"]["combat"] = source["optimizer_steps"]["combat"]
    state["versions"]["combat"] = source["versions"]["combat"]
    state["rng"]["combat"] = source["rng"]["combat"]
    state["training_step"] = source["training_step"]
    state["environment_interactions"] = source["environment_interactions"]
    state["frozen_roles"] = [role for role in source.get("frozen_roles", ()) if role == "combat"]
    state["sil_rng"] = source["sil_rng"]
    scheduler = dict(source["scheduler"])
    scheduler["states"] = {"combat": source["scheduler"]["states"]["combat"], "resource": asdict(PlateauState())}
    progress = {k: v for k, v in source["progress"].items() if k != "last_map_offline"}
    progress.update(last_evaluation=None, best_win_rate=None, last_backup_at=None,
                    evaluation_pending=False, evaluation_step_threshold=None)
    state.update(checkpoint_schema=4, experiment_config=asdict(config), scheduler=scheduler,
                 progress=progress, rng_state=source["rng_state"], vocabulary_hash=source["vocabulary_hash"],
                 reward_alpha=progress["reward_alpha"], training_source={
                     "checkpoint": str(source_path), "sha256": digest, "checkpoint_schema": 3,
                     "iteration": source["training_step"], "environment_interactions": source["environment_interactions"],
                     "versions": dict(source["versions"]), "optimizer_steps": dict(source["optimizer_steps"]),
                     "resource_generation": "g3", "resource_initialization_seed": seed,
                 })
    trainer.load_state_dict(state)
    _atomic_write(output, lambda file: torch.save(state, file), overwrite=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=175, help="Initialization seed for Resource g3")
    args = parser.parse_args()
    migrate(args.source, args.output, seed=args.seed)
    print(args.output)


if __name__ == "__main__":
    main()

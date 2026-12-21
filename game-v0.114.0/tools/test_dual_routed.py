"""Exercise two-policy routing, the trainable map encoder, and checkpoint migration."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, EngineError, VecEnv
from sts2rl.decision_router import ModelRole, route_decision
from sts2rl.entity_models import (
    CombatModel, CombatModelConfig, ResourceModel, ResourceModelConfig,
    collate_entity_observations, collate_resource_observations,
)
from sts2rl.group_rollout import GroupRolloutCollector
from sts2rl.map_gnn import MapTopology
from sts2rl.policy_observation import ResourceObservation
from sts2rl.ppo_inputs import PPOInputCache
from sts2rl.routed_rollout import PolicyVersions
from sts2rl.routed_trainer import PPOConfig, RoutedPPOConfig, RoutedPPOTrainer, decision_gae
from sts2rl.terminal_reward import GameResult, TerminalRewardConfig, terminal_rewards


def test_boss_ranking() -> None:
    config = TerminalRewardConfig(alpha=0.25, max_act2_boss_remaining_hp_ratio=0.5)
    results = [GameResult(32, False, act2_boss_health=hp)
               for hp in ((25, 100), (50, 100), (100, 200), (51, 100), None)]
    rewards = terminal_rewards(results, PolicyVersions(7, 0), config=config)
    assert [r.group_rank for r in rewards] == [1, 2, 2, 4, 1]
    assert rewards[0].final_reward > rewards[1].final_reward == rewards[2].final_reward > -1
    assert rewards[3].final_reward == rewards[4].final_reward == -1


def test_free_travel() -> None:
    with TemporaryFile() as log, VecEnv(1, log=log, compact=True) as env:
        def request(**command):
            env.send(0, command)
            _, response = env.recv_ready(timeout=30)[0]
            if isinstance(response, EngineError):
                raise response
            return response

        reset = dict(op="reset", mode="run", character="DEFECT", ascension=10, seed="ZDBOOTS")
        request(**reset)
        player = json.loads(env.envs[0].player()["snapshot"])
        player["relics"].append({"id": "RELIC.WINGED_BOOTS", "floor_added_to_deck": 1})
        obs = request(**reset, act_start={"act": 1, "player": json.dumps(player)})
        for _ in range(25):
            assert not obs.done
            if obs.decision == DecisionKind.COMBAT:
                obs = request(op="resolve", hp=obs.max_hp)
                continue
            if obs.decision != DecisionKind.MAP:
                obs = request(op="step", action=0)
                continue
            view = obs.map
            assert view is not None
            model_obs = ResourceObservation.from_frame(obs)
            assert model_obs.state.numbers[-1] == view.free_travel_uses > 0
            nodes = {node.entity.instance_id: node for node in view.nodes}
            moves = [action for action in obs.actions if action.kind == ActionKind.MAP_MOVE]
            current = next((node for node in view.nodes if node.current), None)
            extra = set(view.free_travel_successor_ids(current)) if current is not None else set()
            chosen = next((action for action in moves if nodes[action.source].node_id in extra), None)
            if chosen is not None:
                after = request(op="step", action=chosen.action_index)
                assert not after.done and after.map_free_travel_uses == view.free_travel_uses - 1
                assert any(node.current and node.node_id == nodes[chosen.source].node_id for node in after.map.nodes)
                return
            obs = request(op="step", action=moves[0].action_index)
        raise AssertionError("The fixed seed did not produce a legal Winged Boots edge")


def test_rollout_and_ppo() -> None:
    with TemporaryFile() as log, VecEnv(2, log=log, compact=True) as env:
        small = dict(vocab_size=len(env.envs[0].entity_vocabulary()), hidden_size=24, transformer_layers=1,
                     attention_heads=4, ffn_dimension=48, pre_layer_norm=True, dropout=0.,
                     policy_hidden_size=24, critic_hidden_size=24)
        combat = CombatModel(CombatModelConfig(**small))
        resource = ResourceModel(ResourceModelConfig(**small, gnn_hidden_size=8))
        ppo = PPOConfig(minibatch_size=16, target_kl=None)
        trainer = RoutedPPOTrainer(combat, resource, config=RoutedPPOConfig(combat=ppo, resource=ppo),
                                   versions=PolicyVersions(7, 0), seed=9)
        collector = GroupRolloutCollector(env, k=2)
        groups = collector.collect_many(trainer.policies, game_seeds=("ZDGRP", "ZDSMOKE"), character="DEFECT",
                                        ascension=0, policy_seed=67)

    assert collector.profile.gnn_cache_hits > 0
    resource_steps, map_steps, other_map_frames, unique_maps = [], [], [], set()
    for group in groups:
        for episode in group.batch.episodes:
            assert episode.termination == "game_over"
            assert episode.steps[-1].reward == episode.terminal_reward.final_reward
            assert [step.environment_step for step in episode.steps] == list(range(len(episode.steps)))
            resource_chain, = decision_gae(episode)[ModelRole.RESOURCE]
            assert resource_chain.steps == episode.for_model(ModelRole.RESOURCE)
            resource_steps.extend(resource_chain.steps)
            for step in resource_chain.steps:
                obs = step.observation
                assert route_decision(obs) is ModelRole.RESOURCE
                assert step.policy_version == 0 and step.candidate_mask[step.action_index]
                assert math.isfinite(step.old_log_prob) and math.isfinite(step.old_value)
                model_obs = ResourceObservation.from_frame(obs)
                if obs.decision != DecisionKind.MAP:
                    if model_obs.topology is not None:
                        other_map_frames.append(model_obs)
                    continue
                map_steps.append(step)
                assert model_obs.topology is not None and obs.map is not None
                assert model_obs.topology == MapTopology.from_map(obs.map)
                unique_maps.add(model_obs.topology)
                nodes = {node.entity.instance_id: node for node in obs.map.nodes}
                for action, candidate in zip(obs.actions, model_obs.actions, strict=True):
                    if action.kind == ActionKind.MAP_MOVE:
                        assert action.source == candidate.source and nodes[action.source].selectable
    assert len(unique_maps) >= 2 and other_map_frames and map_steps
    assert any(step.observation.ancient_relic_offer for step in resource_steps)
    assert any(len(step.candidate_mask) == 1 and step.old_log_prob == 0. for step in map_steps)

    frames = [step.observation for step in resource_steps]
    cache = PPOInputCache(frames)
    order = np.arange(len(frames) - 1, -1, -1)[:16]
    batch = cache.gather(order, torch.device("cpu"))
    direct = collate_entity_observations([frames[i] for i in order])
    assert batch.maps.frames == direct.maps.frames
    assert batch.maps.graphs == direct.maps.graphs
    torch.testing.assert_close(batch.maps.token_rows, direct.maps.token_rows)
    torch.testing.assert_close(batch.maps.node_rows, direct.maps.node_rows)
    resource.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for actual, expected in zip(resource.score(batch), resource.score(direct), strict=True):
            torch.testing.assert_close(actual, expected)

    graph_obs = other_map_frames[0]
    absent = replace(graph_obs, topology=None, node_refs=(),
                     page=tuple(tok for tok in graph_obs.page if tok.kind not in ("node", "quest")))
    mixed = collate_resource_observations([graph_obs, absent, graph_obs])
    assert len(mixed.maps.graphs) == 1 and not mixed.state.valid[1].all()
    with torch.no_grad():
        output = resource(mixed)
        assert torch.isfinite(output.state_value).all()
        assert not output.action_distribution[~mixed.candidate_mask].any()
        prior = resource.encoder.topology_cache.misses
        resource(mixed)
        assert resource.encoder.topology_cache.misses == prior
        resource.encoder.gnn.update.bias.add_(0.5)
        resource(mixed)
        assert resource.encoder.topology_cache.misses == prior + 1
        resource.encoder.gnn.update.bias.sub_(0.5)

    before = resource.encoder.gnn.update.weight.detach().clone()
    stats = trainer.update(groups)
    assert stats[ModelRole.RESOURCE].samples == len(resource_steps)
    assert stats[ModelRole.RESOURCE].updates and stats[ModelRole.COMBAT].updates
    assert not torch.equal(resource.encoder.gnn.update.weight, before)
    assert trainer.policies.versions == PolicyVersions(8, 1)
    state = trainer.state_dict()
    assert state["sil_replay"]["samples"]
    trainer.load_state_dict(state)
    assert trainer.policies.versions == PolicyVersions(8, 1)
    print(f"Rollout/PPO: {sum(len(g.batch.episodes) for g in groups)} games, {len(map_steps)} map decisions, "
          f"{len(resource_steps)} Resource decisions, {stats[ModelRole.RESOURCE].updates} Resource Adam steps")


def test_migration(source: Path, migrated: Path) -> None:
    old = torch.load(source, weights_only=True, map_location="cpu")
    new = torch.load(migrated, weights_only=True, map_location="cpu")
    assert old["checkpoint_schema"] == 3 and new["checkpoint_schema"] == 4
    assert set(new["models"]) == set(new["optimizers"]) == set(new["versions"]) == {"combat", "resource"}
    for key in ("training_step", "environment_interactions"):
        assert old[key] == new[key]
    assert new["training_source"]["versions"] == old["versions"]
    assert new["training_source"]["optimizer_steps"] == old["optimizer_steps"]
    assert new["versions"]["combat"] == old["versions"]["combat"]
    assert new["optimizer_steps"]["combat"] == old["optimizer_steps"]["combat"]
    assert new["versions"]["resource"] == new["optimizer_steps"]["resource"] == 0
    assert not new["optimizers"]["resource"]["state"] and not new["sil_replay"]["samples"]
    assert new["experiment_config"]["reward"] == old["experiment_config"]["reward"]
    assert new["experiment_config"]["ppo"] == old["experiment_config"]["ppo"]

    def by_name(checkpoint):
        weights = checkpoint["models"]["combat"]
        optimizer = checkpoint["optimizers"]["combat"]
        group, = optimizer["param_groups"]
        return dict(zip(group.get("param_names", weights), group["params"], strict=True)), optimizer["state"]

    old_ids, old_adam = by_name(old)
    new_ids, new_adam = by_name(new)
    weights = new["models"]["combat"]
    assert set(old_ids) - set(new_ids) == {"encoder.path_positions.weight"}
    for name, param in weights.items():
        expected = old["models"]["combat"][name]
        if name == "encoder.type_embedding.weight":
            expected = expected[:len(param)]
        assert torch.equal(param, expected), name
        old_slot = old_adam.get(old_ids[name], {})
        new_slot = new_adam.get(new_ids[name], {})
        assert set(old_slot) == set(new_slot), name
        for key, value in new_slot.items():
            expected = old_slot[key]
            if name == "encoder.type_embedding.weight" and expected.ndim:
                expected = expected[:len(param)]
            assert torch.equal(value, expected), (name, key)
    default = ResourceModel().config
    assert new["model_configs"]["resource"] == vars(default)
    print(f"Migration: verified {len(weights)} Combat tensors and their Adam slots, Resource g3 is fresh")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migration", nargs=2, type=Path, metavar=("SOURCE", "MIGRATED"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    test_boss_ranking()
    test_rollout_and_ppo()
    test_free_travel()
    if args.migration:
        test_migration(*args.migration)


if __name__ == "__main__":
    main()

"""Check routed experiment scheduling, configuration, and checkpoint policies."""
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2env import ActionKind, DecisionKind, EntityVocabulary, Obs, TokenKind, Zone
from sts2env.protocol import FORMAT_VERSION, HEADER_INTS, PUBLIC_CAND_FEATS, TOK_FEATS, TOK_PRIV
from sts2rl.decision_router import ModelRole
from sts2rl.plateau import PlateauConfig, PlateauSchedule, ScheduleConfig
from sts2rl.routed_checkpoint import RoutedCheckpointStore, resolve_checkpoints
from sts2rl.routed_experiment import CheckpointConfig, ExperimentConfig, ExperimentProgress, read_experiment
from sts2rl.routed_rollout import PolicyVersions
from sts2rl.routed_trainer import PPOStats
from sts2rl.terminal_reward import TerminalRewardConfig
from train_routed import advance_reward_gate, card_reward_metrics, evaluate


class Rates:
    def __init__(self) -> None:
        self.rates = {role: 3e-4 for role in ModelRole}

    def learning_rate(self, role: ModelRole) -> float:
        return self.rates[role]

    def set_learning_rate(self, role: ModelRole, rate: float) -> None:
        self.rates[role] = rate


class ExperimentTest(unittest.TestCase):
    def test_reward_gate_advances_one_stage_with_complete_evaluations(self) -> None:
        reward = TerminalRewardConfig()
        report = {"complete": 128, "requested": 128, "act1_clear_rate": .25, "act2_three_win_rate": .25}
        self.assertEqual(advance_reward_gate(reward, report, .25), reward)
        report["act1_clear_rate"] = 33 / 128
        self.assertEqual(advance_reward_gate(reward, report | {"complete": 127}, .25), reward)
        act1 = advance_reward_gate(reward, report, .25)
        self.assertTrue(act1.require_act1_clear)
        self.assertEqual(act1.min_act2_combat_wins, 0)
        act2 = advance_reward_gate(act1, report, .25)
        self.assertFalse(act2.require_act1_clear)
        self.assertEqual(act2.min_act2_combat_wins, 3)
        self.assertEqual(advance_reward_gate(act2, report | {"act2_three_win_rate": 0}, .25), act2)

    def test_act2_boss_gate_uses_complete_evaluation_and_inclusive_threshold(self) -> None:
        reward = TerminalRewardConfig(min_act2_combat_wins=3)
        below = {"complete": 128, "requested": 128, "act2_clear_rate": 12 / 128}
        above = below | {"act2_clear_rate": 13 / 128}
        self.assertEqual(advance_reward_gate(reward, below, None, act2_clear_threshold=.10), reward)
        self.assertEqual(advance_reward_gate(reward, above | {"complete": 127}, None, act2_clear_threshold=.10), reward)
        boss = TerminalRewardConfig(require_act2_clear=True)
        self.assertEqual(advance_reward_gate(reward, above, None, act2_clear_threshold=.10), boss)
        self.assertEqual(advance_reward_gate(reward, above | {"act2_clear_rate": .10}, None,
                                             act2_clear_threshold=.10), boss)
        self.assertEqual(advance_reward_gate(boss, below, None, act2_clear_threshold=.10), boss)

    def test_act2_boss_hp_gate_advances_at_twenty_act3_reaches(self) -> None:
        hp_gate = TerminalRewardConfig(max_act2_boss_remaining_hp_ratio=.25)
        report = {"complete": 128, "requested": 128, "act2_clear_rate": 19 / 128}
        threshold = 20 / 128
        self.assertEqual(advance_reward_gate(hp_gate, report, None, act2_clear_threshold=threshold), hp_gate)
        report["act2_clear_rate"] = threshold
        self.assertEqual(advance_reward_gate(hp_gate, report, None, act2_clear_threshold=threshold),
                         TerminalRewardConfig(require_act2_clear=True))

    def test_default_training_config(self) -> None:
        example = Path(__file__).resolve().parents[1] / "python" / "routed-experiment.toml"
        for config in (ExperimentConfig(), ExperimentConfig.from_toml(example)):
            self.assertEqual(config.rollout.groups_per_iteration, 4)
            self.assertEqual(config.rollout.group_size, 16)
            self.assertEqual(config.runtime.device, "cuda:0")
            self.assertFalse(config.runtime.bf16)

    def test_card_reward_rates_use_unlabeled_card_entities(self) -> None:
        vocab = EntityVocabulary(("<pad>", "<unk>", "CARD.CLAW", "CARD.COLD_SNAP", "ALT:SKIP", "ALT:REROLL"), {})
        tokens = np.array(((TokenKind.GLOBAL, 0, Zone.NONE, -1, 0), (TokenKind.CARD, 2, Zone.OFFER, -1, 0),
                           (TokenKind.CARD, 2, Zone.OFFER, -1, 0), (TokenKind.CARD, 3, Zone.OFFER, -1, 0)), np.int32)
        actions = np.array(((ActionKind.PICK_CARD_REWARD, 1, -1, 0, 0), (ActionKind.PICK_CARD_REWARD, 2, -1, 0, 0),
                            (ActionKind.PICK_CARD_REWARD, 3, -1, 0, 0), (ActionKind.CARD_REWARD_ALT, -1, -1, 4, 0),
                            (ActionKind.CARD_REWARD_ALT, -1, -1, 5, 0)), np.int32)
        header = np.zeros(HEADER_INTS, np.int32)
        header[:4] = FORMAT_VERSION, DecisionKind.CARD_REWARD, len(tokens), len(actions)
        obs = Obs(header, tokens, np.zeros((len(tokens), TOK_FEATS), np.float32),
                  np.zeros((len(tokens), TOK_PRIV), np.float32), actions,
                  np.zeros((len(actions), PUBLIC_CAND_FEATS), np.float32))
        steps = tuple(SimpleNamespace(observation=obs, action_index=i) for i in (1, 3, 4))
        group = SimpleNamespace(batch=SimpleNamespace(episodes=(SimpleNamespace(steps=steps),)))

        self.assertEqual(card_reward_metrics((group,), vocab), {
            "decisions": 3, "picked": 1, "pick_rate": 1 / 3, "alternatives": {"ALT:SKIP": 1, "ALT:REROLL": 1},
            "cards": {"CARD.CLAW": {"offered": 3, "picked": 1, "pick_rate": 1 / 3},
                      "CARD.COLD_SNAP": {"offered": 3, "picked": 0, "pick_rate": 0.}},
        })
        self.assertIsNone(card_reward_metrics((), vocab)["pick_rate"])

    def test_role_plateaus_and_alpha_pause_survive_restore(self) -> None:
        combat, resource, map_role = ModelRole
        role_config = PlateauConfig(enabled=True, patience=2, min_effective_samples=4)
        config = ScheduleConfig(combat=role_config, resource=role_config, map=role_config,
                                pause_iterations_on_alpha_change=2, max_groups_per_iteration=3)
        schedule = PlateauSchedule(config, 1)
        trainer = Rates()

        def metrics(resource_score: float) -> dict[ModelRole, PPOStats]:
            return {combat: PPOStats(8, effective_samples=8, value_explained_variance=.25),
                    resource: PPOStats(8, effective_samples=8, value_explained_variance=resource_score),
                    map_role: PPOStats(2, effective_samples=2, value_explained_variance=.1)}

        self.assertFalse(schedule.step(trainer, metrics(.1), alpha=0.))
        self.assertFalse(schedule.step(trainer, metrics(.2), alpha=0.))
        self.assertEqual(schedule.step(trainer, metrics(.3), alpha=0.), {"combat": 1.5e-4})
        self.assertEqual(schedule.groups_per_iteration, 2)
        self.assertFalse(schedule.step(trainer, metrics(.4), alpha=1.))
        self.assertEqual(schedule.pause_remaining, 1)
        resumed = PlateauSchedule(config, 1)
        resumed.load_state_dict(schedule.state_dict())
        self.assertFalse(resumed.step(trainer, metrics(.5), alpha=1.))
        self.assertFalse(resumed.step(trainer, metrics(.6), alpha=1.))
        self.assertFalse(resumed.step(trainer, metrics(.7), alpha=1.))
        self.assertEqual(resumed.step(trainer, metrics(.8), alpha=1.), {"combat": 7.5e-5})
        self.assertEqual(resumed.groups_per_iteration, 3)
        self.assertEqual(trainer.learning_rate(resource), 3e-4)
        self.assertEqual(trainer.learning_rate(map_role), 3e-4)
        resumed.set_manual_rate(trainer, map_role, 2e-4)
        self.assertEqual(trainer.learning_rate(map_role), 2e-4)

    def test_expanded_config_preserves_all_experiment_overrides(self) -> None:
        config = ExperimentConfig.from_dict({
            "models": {"strategic_path_conditioning": False, "map": {"use_gnn": False, "lookahead_depth": 6}},
            "rollout": {"group_size": 4, "infer_wait_ms": .25},
            "ppo": {"defaults": {"learning_rate": .0003, "gamma_env": .99, "lambda_env": .95},
                    "map": {"learning_rate": .0002}, "lambda_plan": .9, "virtual_value_loss_weight": .25},
            "sil": {"enable": False, "buffer_capacity": 128},
            "schedule": {"map": {"enabled": True}},
            "reward": {"alpha": .2},
            "runtime": {"checkpoint_every": 4},
            "evaluation": {"ascension": 10},
            "checkpoint": {"directory": "out/run", "milestone_dir": "achievements"},
        })
        self.assertFalse(config.models.combat.strategic_path_conditioning)
        self.assertFalse(config.models.map.use_gnn)
        self.assertEqual(config.models.map.lookahead_depth, 6)
        self.assertEqual(config.ppo.lambda_plan, .9)
        self.assertEqual(config.ppo.map.gae_lambda, .95)
        self.assertEqual(config.ppo.resource.gamma, .99)
        self.assertEqual(config.ppo.virtual_value_loss_weight, .25)
        self.assertFalse(config.ppo.sil.enabled)
        self.assertEqual(config.evaluation.ascension, 10)
        self.assertEqual(config.checkpoint.milestone_dir, "achievements")
        self.assertEqual(config, ExperimentConfig.from_dict(asdict(config)))


class CheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = ExperimentConfig(checkpoint=CheckpointConfig(
            directory=str(self.root), latest_path="active/current.pt", backup_dir="copies",
            backup_interval_seconds=10, snapshot_interval_steps=100))
        self.trainer = SimpleNamespace(training_step=0, environment_interactions=0, state_dict=lambda: {
            "training_step": self.trainer.training_step, "environment_interactions": self.trainer.environment_interactions,
        })
        self.progress = ExperimentProgress()
        self.schedule = PlateauSchedule(self.config.schedule, 1)
        self.store = self.make_store(self.progress)

    def make_store(self, progress: ExperimentProgress) -> RoutedCheckpointStore:
        with patch("sts2rl.routed_checkpoint.time", return_value=100):
            return RoutedCheckpointStore(self.config, self.trainer, self.schedule, progress, Random(17), "test")

    def save_round(self, steps: int, now: int) -> None:
        previous = self.trainer.environment_interactions
        self.trainer.environment_interactions = steps
        self.trainer.training_step += 1
        with patch("sts2rl.routed_checkpoint.time", return_value=now):
            self.store.save_iteration(previous)

    def test_cadence_retention_and_checkpoint_paths(self) -> None:
        self.store.save_initial()
        self.assertEqual(read_experiment(self.store.milestones[0])["training_step"], 0)
        self.save_round(99, 109)
        self.assertEqual(read_experiment(self.store.latest)["training_step"], 1)
        self.assertFalse(self.store.backups.exists())
        self.assertFalse(self.store.snapshots.exists())
        self.save_round(101, 110)
        self.assertEqual(read_experiment(self.store.snapshots / "snapshot-000000000100.pt")["environment_interactions"], 101)
        self.assertEqual(len(list(self.store.backups.glob("*.pt"))), 1)
        self.progress = ExperimentProgress(**read_experiment(self.store.latest)["progress"])
        self.store = self.make_store(self.progress)
        self.save_round(102, 119)
        self.assertEqual(len(list(self.store.backups.glob("*.pt"))), 1)
        self.store.backups.joinpath("backup-manual.pt").touch()
        for bucket in range(2, 8):
            self.save_round(bucket * 100, 100 + bucket * 10)
        self.assertEqual(sorted(p.name for p in self.store.backups.glob("backup-[0-9]*.pt")),
                         [f"backup-{stamp * 1_000_000_000}.pt" for stamp in (150, 160, 170)])
        self.assertTrue(self.store.backups.joinpath("backup-manual.pt").exists())
        self.assertEqual(sorted(p.name for p in self.store.snapshots.glob("*.pt")),
                         [f"snapshot-{steps:012d}.pt" for steps in range(300, 800, 100)])
        self.assertEqual(read_experiment(self.store.latest)["environment_interactions"], 700)
        self.assertEqual(read_experiment(self.store.milestones[0])["training_step"], 0)
        relocated = resolve_checkpoints(self.config.checkpoint, directory=self.root / "relocated", output=None,
                                        resume=self.store.snapshots / "snapshot-000000000700.pt")
        self.assertEqual(Path(relocated.directory), self.root / "relocated")
        self.assertEqual(Path(relocated.latest_path), Path("active/current.pt"))
        legacy = resolve_checkpoints(CheckpointConfig(), directory=None, output=None, resume=self.root / "old.pt")
        self.assertEqual(legacy.latest_path, "old.pt")

    def test_best_and_first_milestones_require_a_complete_independent_evaluation(self) -> None:
        self.store.save_initial()
        scores = {"win_rate": .5, "act1_clear_rate": .8, "act3_reach_rate": .8, "ascension": 9,
                  "complete": 100, "requested": 100, "interactions": 50}
        self.progress.evaluation_pending = True
        self.save_round(10, 101)
        self.assertTrue(read_experiment(self.store.latest)["progress"]["evaluation_pending"])
        self.store.save_evaluation(scores | {"complete": 99})
        self.assertFalse(self.store.best.exists())
        self.assertFalse(self.store.milestones[1].exists())
        self.store.save_evaluation(scores)
        baseline = read_experiment(self.store.latest)
        self.assertFalse(baseline["progress"]["evaluation_pending"])
        self.assertEqual(baseline["progress"]["evaluation_interactions"], 100)
        self.assertEqual(self.store.best.read_bytes(), self.store.latest.read_bytes())
        self.assertTrue(self.store.milestones[1].exists())
        self.assertTrue(self.store.milestones[2].exists())
        self.assertFalse(self.store.milestones[3].exists())

        self.save_round(20, 102)
        self.store.save_evaluation(scores | {"win_rate": .53, "ascension": 10})
        self.assertEqual(read_experiment(self.store.best)["training_step"], 1)
        self.assertEqual(read_experiment(self.store.milestones[5])["training_step"], 2)
        self.assertFalse(self.store.milestones[6].exists())
        self.store.save_evaluation(scores | {"win_rate": .55, "ascension": 10})
        self.assertEqual(read_experiment(self.store.best)["training_step"], 2)
        self.save_round(30, 103)
        self.store.save_evaluation(scores | {"win_rate": .9, "ascension": 10})
        self.assertTrue(all(path.exists() for path in self.store.milestones))
        self.assertEqual(read_experiment(self.store.milestones[1])["training_step"], 1)
        self.assertEqual(read_experiment(self.store.milestones[3])["training_step"], 2)
        highest = read_experiment(self.store.milestones[7])
        self.assertEqual(highest["training_step"], 3)
        self.assertEqual(highest["progress"]["last_evaluation"]["win_rate"], .9)
        self.assertEqual(len(list(self.store.best.parent.glob("best-*.pt"))), 3)
        restored = ExperimentProgress(**baseline["progress"])
        resumed = self.make_store(restored)
        resumed.save_evaluation(scores | {"win_rate": .7, "ascension": 10})
        self.assertEqual(read_experiment(resumed.best)["progress"]["best_win_rate"], .9)

    def test_step_snapshots_include_completed_evaluation_and_next_gate(self) -> None:
        spec = replace(self.config.evaluation, evaluate_initial=True, reward_gate_threshold=.25)
        self.config = replace(self.config, evaluation=spec)
        self.store = self.make_store(self.progress)
        report = {"win_rate": 0, "act1_clear_rate": .25, "act3_reach_rate": 0, "ascension": 0,
                  "complete": 128, "requested": 128, "interactions": 256}
        self.progress.evaluation_pending = True
        self.progress.evaluation_step_threshold = 0
        self.store.save_initial()
        self.store.save_evaluation(report)
        initial = read_experiment(self.store.snapshots / "snapshot-000000000000.pt")
        self.assertEqual(initial["environment_interactions"], 0)
        self.assertEqual(initial["progress"]["last_evaluation"], report)

        self.progress.evaluation_pending = True
        self.progress.evaluation_step_threshold = 100
        self.save_round(103, 104)
        snapshot = self.store.snapshots / "snapshot-000000000100.pt"
        self.assertFalse(snapshot.exists())
        self.assertTrue(read_experiment(self.store.latest)["progress"]["evaluation_pending"])
        self.store.config = replace(self.config, reward=TerminalRewardConfig(require_act1_clear=True))
        self.store.save_evaluation(report | {"act1_clear_rate": 33 / 128})
        saved = read_experiment(snapshot)
        self.assertEqual(saved["environment_interactions"], 103)
        self.assertTrue(saved["experiment_config"]["reward"]["require_act1_clear"])
        self.assertFalse(saved["progress"]["evaluation_pending"])

    def test_evaluation_reports_act_reach_at_its_own_ascension(self) -> None:
        config = ExperimentConfig.from_dict({"game": {"ascension": 0}, "evaluation": {"episodes": 4, "ascension": 10}})
        trainer = SimpleNamespace(policies=SimpleNamespace(versions=PolicyVersions(1, 1, 1)))
        episodes = [SimpleNamespace(termination="game_over", act2_combat_wins=wins, final_observation=SimpleNamespace(
            act=act, victory=victory, floor=1))
            for act, victory, wins in ((0, False, 0), (1, False, 2), (2, False, 3), (2, True, 4))]

        def collect(requests, policies, *, policy_seeds):
            self.assertEqual([request["ascension"] for request in requests], [10] * 4)
            self.assertEqual(len(set(policy_seeds)), 4)
            return SimpleNamespace(episodes=episodes)

        collector = SimpleNamespace(collect=collect, profile=SimpleNamespace(interactions=100))
        outcome = evaluate(config, collector, trainer)
        self.assertEqual((outcome["win_rate"], outcome["act1_clear_rate"], outcome["act3_reach_rate"]), (.25, .75, .5))
        self.assertEqual(outcome["act2_three_win_rate"], .5)
        episodes[-1].termination = "stuck"
        outcome = evaluate(config, collector, trainer)
        self.assertEqual((outcome["win_rate"], outcome["act1_clear_rate"], outcome["act3_reach_rate"]), (None, None, None))


if __name__ == "__main__":
    unittest.main()

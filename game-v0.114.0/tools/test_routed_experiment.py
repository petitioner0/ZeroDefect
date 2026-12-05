"""Check per-model scheduling, reward transitions, and experiment config round trips."""
from dataclasses import asdict
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from sts2rl.decision_router import ModelRole
from sts2rl.plateau import PlateauConfig, PlateauSchedule, ScheduleConfig
from sts2rl.routed_experiment import ExperimentConfig
from sts2rl.routed_trainer import PPOStats


class Rates:
    def __init__(self) -> None:
        self.rates = {role: 3e-4 for role in ModelRole}

    def learning_rate(self, role: ModelRole) -> float:
        return self.rates[role]

    def set_learning_rate(self, role: ModelRole, rate: float) -> None:
        self.rates[role] = rate


class ExperimentTest(unittest.TestCase):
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
        })
        self.assertFalse(config.models.combat.strategic_path_conditioning)
        self.assertFalse(config.models.map.use_gnn)
        self.assertEqual(config.models.map.lookahead_depth, 6)
        self.assertEqual(config.ppo.lambda_plan, .9)
        self.assertEqual(config.ppo.map.gae_lambda, .95)
        self.assertEqual(config.ppo.resource.gamma, .99)
        self.assertEqual(config.ppo.virtual_value_loss_weight, .25)
        self.assertFalse(config.ppo.sil.enabled)
        self.assertEqual(config, ExperimentConfig.from_dict(asdict(config)))


if __name__ == "__main__":
    unittest.main()

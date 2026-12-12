"""Fixed start, constant sigma and the reward's k scale (#28): the knobs that make a reward
comparison one variable. Each must leave the default behaviour untouched."""

import math
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

from ksp_sim.environment import Environment, fixed_start_state
from ksp_sim.reward import orbital_reward
from ksp_sim.rl import train as train_module
from ksp_sim.rl.config import TrainConfig
from tests.helpers import KERBIN, R_K, TARGET_ALT


def grazing_env(**kwargs):
    return Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=10,
                       start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0, **kwargs)


class TestFixedStart(unittest.TestCase):
    def test_grazing_start_has_its_apsides_at_75_km_and_the_surface(self):
        ship = grazing_env(seed=0).ship
        self.assertAlmostEqual(ship.r_apoapsis, R_K + TARGET_ALT, delta=1.0)
        self.assertAlmostEqual(ship.r_periapsis, R_K, delta=1.0)
        v_circ = KERBIN.orbital_velocity_mps(altitude_m=TARGET_ALT)
        self.assertAlmostEqual(ship.norm_velocity_mps / v_circ, math.sqrt(2 * R_K / (2 * R_K + TARGET_ALT)), places=9)

    def test_without_the_other_apsis_the_start_is_circular(self):
        position, velocity = fixed_start_state(KERBIN, 85.0e3)
        self.assertAlmostEqual(np.linalg.norm(velocity), KERBIN.orbital_velocity_mps(altitude_m=85.0e3), places=6)
        self.assertAlmostEqual(position[0], R_K + 85.0e3)

    def test_a_fixed_start_ignores_the_curriculum_and_the_seed(self):
        a = grazing_env(seed=1, progress_signal=0.0).ship
        b = grazing_env(seed=2, progress_signal=1.0e6).ship
        np.testing.assert_array_equal(a.position_m, b.position_m)
        np.testing.assert_array_equal(a.velocity_mps, b.velocity_mps)

    def test_without_a_fixed_start_the_curriculum_still_draws_the_start(self):
        a = Environment(model=None, reinforcement_learning=False, max_steps=10, seed=1, progress_signal=1.0e6).ship
        b = Environment(model=None, reinforcement_learning=False, max_steps=10, seed=2, progress_signal=1.0e6).ship
        self.assertFalse(np.array_equal(a.velocity_mps, b.velocity_mps))


class TestRewardScale(unittest.TestCase):
    ORBITS = [(R_K + 75e3, R_K + 75e3), (R_K + 86.5e3, R_K + 75.9e3), (R_K + 69e3, R_K + 69e3),
              (R_K + 75e3, R_K), (R_K + 134e3, R_K + 119e3)]

    def test_scale_one_is_the_reward_as_it_was(self):
        for ra, rp in self.ORBITS:
            self.assertEqual(orbital_reward(ra, rp, R_K, TARGET_ALT, k_scale=1.0),
                             orbital_reward(ra, rp, R_K, TARGET_ALT))

    def test_scale_multiplies_both_k(self):
        for ra, rp in self.ORBITS:
            for s in (10.0, 100.0):
                self.assertAlmostEqual(orbital_reward(ra, rp, R_K, TARGET_ALT, k_scale=s),
                                       orbital_reward(ra, rp, R_K, TARGET_ALT, circularity_k=20.0 * s,
                                                      proximity_k=10.0 * s), places=12)

    def test_narrower_scores_misses_lower_and_the_target_the_same(self):
        target, *misses = self.ORBITS
        self.assertEqual(orbital_reward(*target, R_K, TARGET_ALT, k_scale=100.0), 1.0)
        for ra, rp in misses:
            r1, r10, r100 = (orbital_reward(ra, rp, R_K, TARGET_ALT, k_scale=s) for s in (1.0, 10.0, 100.0))
            self.assertGreater(r1, r10)
            self.assertGreater(r10, r100)

    def test_the_environment_scores_with_its_scale(self):
        """At the grazing start: 0.905 at scale 1, 0.368 at 10, ~0 at 100 (#28)."""
        values = []
        for s in (1.0, 10.0, 100.0):
            env = grazing_env(seed=0, reward_k_scale=s)
            env.calculate_rewards()
            values.append(env.orbital_reward_value)
        self.assertAlmostEqual(values[0], 0.905, places=3)
        self.assertAlmostEqual(values[1], 0.368, places=3)
        self.assertLess(values[2], 1e-3)


class TestConstantSigma(unittest.TestCase):
    def test_constant_sigma_ignores_the_schedule(self):
        for p in (0.0, 0.4, 1.0e6):
            self.assertEqual(Environment(model=None, max_steps=10, seed=0, progress_signal=p, sigma=0.06).sigma, 0.06)


class TestConfig(unittest.TestCase):
    def test_defaults_change_nothing(self):
        c = TrainConfig()
        self.assertIsNone(c.start_alt_m)
        self.assertIsNone(c.start_other_apsis_alt_m)
        self.assertIsNone(c.sigma)
        self.assertEqual(c.reward_k_scale, 1.0)

    def test_grazing_config_differs_from_circularise_only_in_the_fixed_conditions(self):
        a = TrainConfig.load("configs/circularise.toml").to_dict()
        b = TrainConfig.load("configs/grazing.toml").to_dict()
        differ = {k for k in a if a[k] != b[k]}
        self.assertEqual(differ, {"start_alt_m", "start_other_apsis_alt_m", "sigma"})
        self.assertEqual((b["start_alt_m"], b["start_other_apsis_alt_m"], b["sigma"]), (75000.0, 0.0, 0.06))

    def test_cli_overrides_reach_the_config(self):
        with mock.patch.object(train_module, "train") as fake:
            train_module.main(["--config", "configs/grazing.toml", "--run-dir", "unused",
                               "--reward-k-scale", "10", "--sigma", "0.05"])
        config = fake.call_args[0][0]
        self.assertEqual(config.reward_k_scale, 10.0)
        self.assertEqual(config.sigma, 0.05)
        self.assertEqual(config.start_alt_m, 75000.0)

    @pytest.mark.tf  # train() imports TensorFlow; CI runs this in the rl job
    def test_training_passes_the_fixed_conditions_to_collect(self):
        config = TrainConfig.load("configs/grazing.toml", reward_k_scale=10.0)
        captured = {}

        def fake_collect(*args, **kwargs):
            captured.update(kwargs)
            raise StopIteration

        config.epochs = 1
        with tempfile.TemporaryDirectory() as run_dir, \
                mock.patch.object(train_module, "collect", side_effect=fake_collect):
            with self.assertRaises(StopIteration):
                train_module.train(config, run_dir, log=lambda line: None)
        self.assertEqual(captured["sigma"], 0.06)
        self.assertEqual(captured["start_alt_m"], 75000.0)
        self.assertEqual(captured["start_other_apsis_alt_m"], 0.0)
        self.assertEqual(captured["reward_k_scale"], 10.0)


if __name__ == "__main__":
    unittest.main()

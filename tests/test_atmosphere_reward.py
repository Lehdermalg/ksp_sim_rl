"""`atmosphere_reward`: how the reward treats a periapsis inside the atmosphere (#28, FINDINGS C1
link 11). "gate" pays nothing while the periapsis is in the air, "taper" is #27's linear taper,
and "none", the default, is the reward as it was."""

import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

from ksp_sim.environment import Environment
from ksp_sim.reward import ATMOSPHERE_FLOOR, orbital_reward
from ksp_sim.rl import train as train_module
from ksp_sim.rl.config import TrainConfig
from ksp_sim.rl.rollouts import collect
from tests.helpers import KERBIN, MU, R_K, TARGET_ALT

H = KERBIN.altitude_cutoff_m

# (ra, rp) radii: link 10's k10 orbits, one below and one above 70 km; deep in the air; at the
# surface; sub-orbital; and clear of the atmosphere.
K10_S1 = (R_K + 75.6e3, R_K + 69.2e3)
K10_S3 = (R_K + 77.7e3, R_K + 71.9e3)
CASES = (K10_S1, K10_S3, (R_K + 85e3, R_K + 46e3), (R_K + TARGET_ALT, R_K), (R_K + TARGET_ALT, R_K - 2e5),
         (R_K + TARGET_ALT, R_K + TARGET_ALT), (800e3, 671e3))


def r(ra, rp, mode, k_scale=1.0):
    return orbital_reward(ra, rp, R_K, TARGET_ALT, k_scale=k_scale, atmosphere=mode, atmosphere_m=H)


class TestNone(unittest.TestCase):
    def test_none_is_the_reward_as_it_was(self):
        for ra, rp in CASES:
            for k in (1.0, 10.0):
                self.assertEqual(r(ra, rp, "none", k), orbital_reward(ra, rp, R_K, TARGET_ALT, k_scale=k))

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            r(*K10_S3, "gated")


class TestGate(unittest.TestCase):
    def test_link_10_orbits_are_separated(self):
        """At k10 the reward scored k10-s1's decaying orbit 0.994 and k10-s3's stable one 0.996
        (FINDINGS C1 link 10). With the gate the decaying one scores 0."""
        self.assertEqual(r(*K10_S1, "gate", 10.0), 0.0)
        self.assertEqual(r(*K10_S3, "gate", 10.0), r(*K10_S3, "none", 10.0))
        self.assertGreater(r(*K10_S3, "gate", 10.0), 0.99)

    def test_zero_everywhere_below_the_top_of_the_atmosphere(self):
        for rp in (R_K + H - 1.0, R_K + 46e3, R_K, R_K - 2e5):
            self.assertEqual(r(R_K + TARGET_ALT, rp, "gate"), 0.0)

    def test_orbits_clear_of_the_air_are_unchanged(self):
        for ra, rp in ((R_K + H + 1.0, R_K + H + 1.0), K10_S3, (800e3, 671e3)):
            self.assertEqual(r(ra, rp, "gate"), r(ra, rp, "none"))


class TestTaper(unittest.TestCase):
    """#27's taper, ported onto the current reward."""

    def test_linear_in_the_air(self):
        ra, rp = K10_S1
        expected = r(ra, rp, "none", 10.0) * (ATMOSPHERE_FLOOR + (1 - ATMOSPHERE_FLOOR) * 69.2e3 / H)
        self.assertAlmostEqual(r(ra, rp, "taper", 10.0), expected, places=12)

    def test_periapsis_in_the_air_scores_clearly_lower(self):
        """#27's regression (#16): ra/rp 745/646 km, a periapsis at 46 km, against 72 km."""
        self.assertLess(r(745.3e3, 645.8e3, "taper"), 0.85 * r(745.3e3, 672.0e3, "taper"))

    def test_continuous_at_the_top_of_the_atmosphere_and_at_the_surface(self):
        ra = R_K + TARGET_ALT + 5.0e3
        self.assertLess(abs(r(ra, R_K + H - 1.0, "taper") - r(ra, R_K + H + 1.0, "taper")), 1e-4)
        self.assertLess(abs(r(ra, R_K - 1.0, "taper") - r(ra, R_K + 1.0, "taper")), 1e-3)

    def test_raising_periapsis_still_pays_everywhere(self):
        target_r = R_K + TARGET_ALT
        values = [r(target_r, rp, "taper") for rp in np.linspace(3.0e5, target_r, 200)]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:])))

    def test_orbits_clear_of_the_air_are_unchanged(self):
        for ra, rp in (K10_S3, (800e3, 671e3), (R_K + TARGET_ALT, R_K + TARGET_ALT)):
            self.assertEqual(r(ra, rp, "taper"), r(ra, rp, "none"))


class EngineOff:
    """Throttle in its off dead-zone, no turning, and a critic that says every state is worth 0."""

    def __call__(self, obs, training: bool = False):
        n = np.asarray(obs).shape[0]
        return np.tile([0.0, 0.5], (n, 1)), np.zeros((n, 1))


class TestEnvironment(unittest.TestCase):
    def grazing(self, mode):
        env = Environment(model=EngineOff(), reinforcement_learning=True, dt=1.0, max_steps=5, sigma=0.0,
                          seed=5, start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0,
                          reward_k_scale=10.0, atmosphere_reward=mode)
        env.simulate_flight()
        return env

    def test_environment_applies_the_mode(self):
        """From the grazing start (periapsis at the surface) the gate pays only the alive bonus,
        the taper half the reward, and none the reward as it was."""
        none, gate, taper = (self.grazing(m) for m in ("none", "gate", "taper"))
        np.testing.assert_allclose(gate.episode_rewards, Environment.W_ALIVE)
        np.testing.assert_allclose(np.array(taper.episode_rewards) - Environment.W_ALIVE,
                                   ATMOSPHERE_FLOOR * (np.array(none.episode_rewards) - Environment.W_ALIVE),
                                   rtol=1e-3)
        self.assertGreater(min(none.episode_rewards), 0.3)  # ~0.38 at k10 from the grazing start

    def test_environment_uses_the_planets_atmosphere(self):
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=10, seed=0,
                          atmosphere_reward="taper")
        ra, rp = 745.3e3, 645.8e3
        a = 0.5 * (ra + rp)
        ship = env.ship
        ship.position_m = np.array([ra, 0.0])
        ship.velocity_mps = np.array([0.0, np.sqrt(MU * (2.0 / ra - 1.0 / a))])
        ship.calculate_properties(planet=env.planet)
        ship.calculate_ra_rp(planet=env.planet)
        env.calculate_rewards()
        expected = orbital_reward(ship.r_apoapsis, ship.r_periapsis, R_K, env.target_alt_m,
                                  atmosphere="taper", atmosphere_m=H)
        self.assertAlmostEqual(env.orbital_reward_value, expected, places=9)

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=10, seed=0,
                        atmosphere_reward="gated")

    def test_collect_passes_it_on(self):
        _, stats = collect(EngineOff(), n_episodes=1, max_steps=5, dt=1.0, epoch=0, progress_signal=0.0,
                           base_seed=5, sigma=0.0, start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0,
                           atmosphere_reward="gate")
        self.assertAlmostEqual(stats["mean_step_reward"], Environment.W_ALIVE)


class TestConfig(unittest.TestCase):
    def test_default_is_none(self):
        self.assertEqual(TrainConfig().atmosphere_reward, "none")

    def test_cli_flag_sets_it(self):
        for argv, expected in ((["--atmosphere-reward", "gate"], "gate"),
                               (["--atmosphere-reward", "taper"], "taper"), ([], "none")):
            with mock.patch.object(train_module, "train") as fake:
                train_module.main(["--config", "configs/grazing.toml", "--run-dir", "unused", *argv])
            self.assertEqual(fake.call_args[0][0].atmosphere_reward, expected)

    @pytest.mark.tf  # train() imports TensorFlow; CI runs this in the rl job
    def test_training_passes_it_to_collect(self):
        config = TrainConfig.load("configs/grazing.toml", epochs=1, atmosphere_reward="gate")
        captured = {}

        def fake_collect(*args, **kwargs):
            captured.update(kwargs)
            raise StopIteration

        with tempfile.TemporaryDirectory() as run_dir, \
                mock.patch.object(train_module, "collect", side_effect=fake_collect):
            with self.assertRaises(StopIteration):
                train_module.train(config, run_dir, log=lambda line: None)
        self.assertEqual(captured["atmosphere_reward"], "gate")


if __name__ == "__main__":
    unittest.main()

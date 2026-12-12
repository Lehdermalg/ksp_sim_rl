"""The helmsman's executor and scripted baseline (#59, FINDINGS C5). An ordered burn is flown
exactly; the scripted helmsman must fly Gate 0a's evaluation before a learned one is trusted
(CLAUDE.md, Verification)."""

import math
import tempfile
import unittest

import numpy as np
import pytest

from ksp_sim.environment import Environment
from ksp_sim.helmsman import (CRASH_REWARD, DECISIONS_MAX, DV_DEADZONE, DV_MAX_MPS, Burn, HelmsmanEpisode,
                              decode, encode, fly, scripted_order, true_anomaly)
from tests.helpers import TARGET_ALT

HARDEST = 1.0e6


def episode(seed=0, **start):
    start = start or {"start_alt_m": TARGET_ALT, "start_other_apsis_alt_m": 0.0}
    env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=seed, **start)
    return HelmsmanEpisode.from_environment(env)


def alt_km(r):
    return (r - 600.0e3) / 1e3


class TestActions(unittest.TestCase):
    def test_round_trip(self):
        for burn in (Burn(math.pi, 70.0, 0.0), Burn(0.3, 412.5, math.pi), Burn(5.0, 1.0, -0.7)):
            back = decode(encode(burn))
            self.assertAlmostEqual(back.true_anomaly_rad, burn.true_anomaly_rad % (2 * math.pi), places=9)
            self.assertAlmostEqual(back.dv_mps, burn.dv_mps, places=9)
            self.assertAlmostEqual(math.cos(back.angle_rad), math.cos(burn.angle_rad), places=9)
            self.assertAlmostEqual(math.sin(back.angle_rad), math.sin(burn.angle_rad), places=9)

    def test_dead_zone_means_done(self):
        self.assertEqual(decode([0.5, DV_DEADZONE, 0.5]).dv_mps, 0.0)
        self.assertAlmostEqual(decode([0.5, 1.0, 0.5]).dv_mps, DV_MAX_MPS)

    def test_middle_of_the_box_is_apoapsis_and_prograde(self):
        b = decode([0.5, 0.5, 0.5])
        self.assertAlmostEqual(b.true_anomaly_rad, math.pi)
        self.assertAlmostEqual(b.angle_rad, 0.0)


class TestExecutor(unittest.TestCase):
    def test_burn_delivers_what_was_ordered(self):
        ep = episode()
        v0 = ep.ship.norm_velocity_mps
        delivered = ep.burn(70.0, 0.0)
        self.assertAlmostEqual(delivered, 70.0, delta=1e-3)
        self.assertGreater(ep.ship.norm_velocity_mps, v0 + 69.0)  # prograde, a few seconds of gravity aside

    def test_burn_holds_its_inertial_direction_without_turning(self):
        ep = episode()
        ep.burn(300.0, 0.0)
        att = ep.ship.attitude_rad
        self.assertEqual(ep.ship.pitch_rate_radps, 0.0)
        self.assertAlmostEqual(att, math.atan2(*ep.ship.velocity_mps[::-1]), delta=0.2)

    def test_coast_to_apoapsis(self):
        ep = episode(start_alt_m=TARGET_ALT, start_other_apsis_alt_m=120.0e3)  # starts at periapsis
        self.assertAlmostEqual(true_anomaly(ep.ship, ep.planet), 0.0, delta=1e-3)
        ep.coast_to(math.pi)
        self.assertAlmostEqual(alt_km(np.linalg.norm(ep.ship.position_m)), 120.0, delta=0.1)
        a = 0.5 * ((600.0e3 + TARGET_ALT) + (600.0e3 + 120.0e3))
        half_period = math.pi * math.sqrt(a ** 3 / ep.planet.gravitational_parameter)
        self.assertAlmostEqual(ep.t, half_period, delta=1.0)  # 974 s; the coast steps 1 s

    def test_done_first_coasts_to_the_end(self):
        ep = episode()
        reward = ep.step([0.5, 0.0, 0.5])
        self.assertTrue(ep.done)
        self.assertEqual(ep.outcome, "crashed")  # the grazing start, left alone, hits the ground
        self.assertEqual(reward, CRASH_REWARD)
        self.assertEqual(ep.burns, [])

    def test_at_most_decisions_max(self):
        ep = episode()
        n = 0
        while not ep.done:
            ep.step(encode(Burn(math.pi, 1.0, 0.0)))
            n += 1
        self.assertLessEqual(n, DECISIONS_MAX)


class TestReward(unittest.TestCase):
    def test_a_periapsis_in_the_air_pays_half(self):
        low = episode(start_alt_m=75.6e3, start_other_apsis_alt_m=69.2e3)
        high = episode(start_alt_m=77.7e3, start_other_apsis_alt_m=71.9e3)
        for ep in (low, high):
            ep.finish()
        self.assertEqual(low.outcome, "decaying")
        self.assertEqual(high.outcome, "on_target")
        self.assertLess(low.reward(), 0.55 * high.reward())

    def test_delta_v_costs(self):
        a, b = episode(start_alt_m=TARGET_ALT), episode(start_alt_m=TARGET_ALT)
        b.ship.dv_spent_mps = 500.0
        self.assertAlmostEqual(a.reward() - b.reward(), 0.1, places=9)


class TestScriptedHelmsman(unittest.TestCase):
    def test_grazing_start_in_one_burn(self):
        ep = fly(episode(), scripted_order)
        self.assertEqual(ep.outcome, "on_target")
        self.assertEqual(len(ep.burns), 1)
        self.assertTrue(60.0 < ep.ship.dv_spent_mps < 80.0)

    def test_gate_0a_evaluation_starts(self):
        """The scripted bar on Gate 0a's evaluation seeds: 8/8 on target."""
        for seed in range(424242, 424250):
            ep = fly(episode(seed=seed, progress_signal=HARDEST), scripted_order)
            self.assertEqual(ep.outcome, "on_target", f"seed {seed}")
            self.assertLessEqual(len(ep.burns), 3)


@pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
class TestTraining(unittest.TestCase):
    def test_one_epoch_trains_and_evaluates(self):
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "2", "--seed", "1"])
            import json, os
            result = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            self.assertEqual(result["hardest"]["episodes"], 8)
            self.assertEqual(result["fixed_grazing"]["episodes"], 1)
            self.assertTrue(os.path.exists(os.path.join(run_dir, "latest.weights.h5")))


if __name__ == "__main__":
    unittest.main()

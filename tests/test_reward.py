"""Reward shaping."""

import unittest

import numpy as np

from ksp_sim.environment import Environment
from ksp_sim.reward import orbital_reward
from tests.helpers import R_K, TARGET_ALT


class TestReward(unittest.TestCase):
    def r(self, ra, rp):
        return orbital_reward(ra, rp, R_K, TARGET_ALT)

    def test_perfect_orbit_scores_maximum(self):
        """REGRESSION (v18): a perfect 75 km circular orbit scored -0.02, the same as a crash."""
        target_r = R_K + TARGET_ALT
        self.assertAlmostEqual(self.r(target_r, target_r), 1.0, places=9)

    def test_bounded_between_zero_and_one(self):
        for ra in np.linspace(1.0e3, 2.0e6, 60):
            for rp in np.linspace(0.0, ra, 40):
                v = self.r(ra, rp)
                self.assertTrue(0.0 <= v <= 1.0, f"ra={ra} rp={rp} -> {v}")
                self.assertTrue(np.isfinite(v))

    def test_fuel_bonus_is_gated_on_being_in_orbit(self):
        """Ungated, 'sit on the pad with full tanks' outscores a launch attempt."""
        env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                          dt=1.0, max_steps=10, seed=0)
        env.calculate_rewards()
        self.assertLess(env.step_reward, 0.02)
        self.assertAlmostEqual(env.orbital_reward_value, 0.0, places=6)

    def test_no_negative_floor(self):
        """A negative per-step floor makes early termination profitable."""
        self.assertGreaterEqual(self.r(float("inf"), 0.0), 0.0)
        self.assertGreaterEqual(self.r(1.0e6, 0.0), 0.0)

    def test_raising_periapsis_is_monotonically_rewarded(self):
        """The dense signal the agent actually climbs: from the 0.8*v_circ start, every metre
        of periapsis gained must pay."""
        target_r = R_K + TARGET_ALT
        prev = -1.0
        for rp in np.linspace(3.0e5, target_r, 50):
            v = self.r(target_r, rp)
            self.assertGreater(v, prev, f"reward not increasing at rp={rp}")
            prev = v

    def test_eccentric_orbit_scores_below_circular(self):
        target_r = R_K + TARGET_ALT
        circular = self.r(target_r, target_r)
        eccentric = self.r(target_r * 1.3, target_r * 0.7)  # same semi-major axis
        self.assertLess(eccentric, circular * 0.5)

    def test_wrong_altitude_scores_below_target(self):
        target_r = R_K + TARGET_ALT
        self.assertLess(self.r(target_r * 1.5, target_r * 1.5), self.r(target_r, target_r))

    def test_continuous_at_the_surface(self):
        target_r = R_K + TARGET_ALT
        below = self.r(target_r, R_K - 1.0)
        above = self.r(target_r, R_K + 1.0)
        self.assertLess(abs(below - above), 1e-3)

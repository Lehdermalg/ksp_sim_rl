"""Reward shaping."""

import unittest

import numpy as np

from ksp_sim.environment import Environment
from ksp_sim.reward import orbital_reward
from tests.helpers import KERBIN, MU, R_K, TARGET_ALT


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


class TestAtmosphereTaper(unittest.TestCase):
    """#16: an orbit whose periapsis dips into the atmosphere decays from drag unless the engine
    keeps propping it up. That is not "payload in low Kerbin orbit", and it must not score
    like one."""

    H = KERBIN.altitude_cutoff_m

    def r(self, ra, rp):
        return orbital_reward(ra, rp, R_K, TARGET_ALT, atmosphere_m=self.H)

    def test_periapsis_in_the_air_scores_clearly_lower(self):
        """REGRESSION (#16): the epoch-44 policy parked at ra/rp 745/646 km (periapsis at 46 km
        altitude) and scored 0.894, against 0.925 for the same apoapsis with the periapsis at
        72 km: a ratio of 0.967. Trained policies sat at 48 km periapsis on 0.987."""
        dipping = self.r(745.3e3, 645.8e3)
        clear = self.r(745.3e3, 672.0e3)
        self.assertLess(dipping, 0.85 * clear)
        self.assertLess(self.r(679.03e3, 648.49e3), 0.9)

    def test_continuous_at_the_top_of_the_atmosphere(self):
        ra, top = R_K + TARGET_ALT + 5.0e3, R_K + self.H
        self.assertLess(abs(self.r(ra, top - 1.0) - self.r(ra, top + 1.0)), 1e-4)

    def test_continuous_at_the_surface(self):
        ra = R_K + TARGET_ALT
        self.assertLess(abs(self.r(ra, R_K - 1.0) - self.r(ra, R_K + 1.0)), 1e-3)

    def test_raising_periapsis_still_pays_everywhere(self):
        """The dense signal from the 0.8 v_circ start, about 280 km below the surface, must
        survive: a taper that is zero at the surface would erase it."""
        target_r = R_K + TARGET_ALT
        prev = -1.0
        for rp in np.linspace(3.0e5, target_r, 200):
            v = self.r(target_r, rp)
            self.assertGreater(v, prev, f"reward not increasing at rp={rp}")
            prev = v

    def test_stable_orbits_are_unchanged(self):
        for ra, rp in ((R_K + TARGET_ALT, R_K + TARGET_ALT), (687.82e3, 682.56e3), (800e3, 671e3)):
            self.assertEqual(self.r(ra, rp), orbital_reward(ra, rp, R_K, TARGET_ALT))

    def test_environment_uses_the_planets_atmosphere(self):
        """The environment, not only the function, must apply the taper."""
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=10, seed=0)
        ra, rp = 745.3e3, 645.8e3
        a = 0.5 * (ra + rp)
        ship = env.ship
        ship.position_m = np.array([ra, 0.0])
        ship.velocity_mps = np.array([0.0, np.sqrt(MU * (2.0 / ra - 1.0 / a))])
        ship.calculate_properties(planet=env.planet)
        ship.calculate_ra_rp(planet=env.planet)
        env.calculate_rewards()
        expected = orbital_reward(ship.r_apoapsis, ship.r_periapsis, R_K, env.target_alt_m,
                                  atmosphere_m=self.H)
        self.assertAlmostEqual(env.orbital_reward_value, expected, places=9)
        self.assertLess(env.orbital_reward_value, 0.8)

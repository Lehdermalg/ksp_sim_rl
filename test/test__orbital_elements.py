"""Regression tests for Rocket.calculate_ra_rp.

The periapsis used to be computed as `0.5*|f2 - f1| - a`, which equals `a*e - a = -a*(1 - e)`:
negative for every bound orbit. Any reward built on it saw a perfect circular orbit and a
crash trajectory as the same thing.
"""
import math
import unittest
from copy import deepcopy

import numpy as np

from planet import Planets
from rocket import Rockets

TARGET_ALT_M = 75.0e3


class TestApsides(unittest.TestCase):
    def setUp(self):
        self.planet = Planets.Kerbin.value
        self.mu = self.planet.gravitational_parameter
        self.r0 = self.planet.radius_m + TARGET_ALT_M
        self.v_circ = math.sqrt(self.mu / self.r0)

    def apsides(self, velocity_factor: float):
        ship = deepcopy(Rockets.triple_boar_408t.value)
        ship.position_m = np.array([self.r0, 0.0])
        ship.velocity_mps = np.array([0.0, self.v_circ * velocity_factor])
        ship.calculate_ra_rp(planet=self.planet)
        r_apo, r_peri = (float(x) for x in ship.r_apo_peri)
        return r_apo, r_peri

    def expected(self, velocity_factor: float):
        """Vis-viva, independent of the code under test."""
        v = self.v_circ * velocity_factor
        a = 1.0 / (2.0 / self.r0 - v * v / self.mu)
        h = self.r0 * v
        e = math.sqrt(max(0.0, 1.0 - h * h / (self.mu * a)))
        return a * (1.0 + e), a * (1.0 - e)

    def test_circular_orbit_has_equal_apsides(self):
        r_apo, r_peri = self.apsides(1.0)
        self.assertAlmostEqual(r_apo, self.r0, delta=1.0)
        self.assertAlmostEqual(r_peri, self.r0, delta=1.0)

    def test_periapsis_is_positive_for_bound_orbits(self):
        for vf in (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20):
            r_apo, r_peri = self.apsides(vf)
            self.assertGreater(r_peri, 0.0, f"velocity factor {vf}")
            self.assertLessEqual(r_peri, r_apo + 1e-6, f"velocity factor {vf}")

    def test_apsides_match_vis_viva(self):
        for vf in (0.80, 0.95, 1.00, 1.10, 1.20):
            r_apo, r_peri = self.apsides(vf)
            exp_apo, exp_peri = self.expected(vf)
            self.assertAlmostEqual(r_apo / exp_apo, 1.0, places=9, msg=f"apoapsis at {vf}")
            self.assertAlmostEqual(r_peri / exp_peri, 1.0, places=9, msg=f"periapsis at {vf}")

    def test_escape_trajectory_has_infinite_apoapsis(self):
        r_apo, r_peri = self.apsides(1.5)  # above escape velocity (sqrt(2) * v_circ)
        self.assertTrue(math.isinf(r_apo))
        self.assertAlmostEqual(r_peri, self.r0, delta=1.0)

    def test_slow_start_is_suborbital(self):
        """0.8 of circular velocity at 75 km puts the periapsis inside the planet."""
        _, r_peri = self.apsides(0.80)
        self.assertLess(r_peri, self.planet.radius_m)


if __name__ == "__main__":
    unittest.main()

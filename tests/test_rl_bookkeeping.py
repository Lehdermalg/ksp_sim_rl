"""Evaluation criteria and run metadata of `ksp_sim.rl`. No TensorFlow needed."""

import os
import tempfile
import unittest

from ksp_sim.rl.evaluate import is_stable_orbit
from ksp_sim.rl.train import _git_meta
from tests.helpers import KERBIN, R_K, make_ship


def ship_at(alt_m, v_factor):
    ship = make_ship(alt_m=alt_m, v_factor=v_factor)
    ship.calculate_ra_rp(KERBIN)
    return ship


class TestStableOrbit(unittest.TestCase):
    def test_circular_orbit_above_the_atmosphere_is_stable(self):
        self.assertTrue(is_stable_orbit(ship_at(75.0e3, 1.0), KERBIN))

    def test_escape_trajectory_is_not_stable(self):
        """REGRESSION (PR #14 review): a hyperbolic trajectory has a finite periapsis above the
        atmosphere, which was all the criterion checked."""
        ship = ship_at(75.0e3, 1.5)
        self.assertGreater(ship.eccentricity, 1.0)
        self.assertGreater(ship.r_periapsis, R_K + KERBIN.altitude_cutoff_m)
        self.assertFalse(is_stable_orbit(ship, KERBIN))

    def test_periapsis_inside_the_atmosphere_is_not_stable(self):
        ship = ship_at(75.0e3, 0.99)  # periapsis ~49 km: above the ground, inside the air
        self.assertLess(ship.r_periapsis, R_K + KERBIN.altitude_cutoff_m)
        self.assertFalse(is_stable_orbit(ship, KERBIN))

    def test_crashed_ship_is_not_stable(self):
        ship = ship_at(75.0e3, 1.0)
        ship.crashed = True
        self.assertFalse(is_stable_orbit(ship, KERBIN))


class TestGitMeta(unittest.TestCase):
    def test_outside_a_repository_nothing_is_claimed(self):
        """REGRESSION (PR #14 review): outside git, `dirty` read False, i.e. "clean"."""
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(_git_meta(d), {"commit": None, "dirty": None})

    def test_inside_this_repository(self):
        here = os.path.dirname(os.path.abspath(__file__))
        meta = _git_meta(here)
        if meta["commit"] is None:
            self.skipTest("not running from a git checkout")
        self.assertEqual(len(meta["commit"]), 40)
        self.assertIsInstance(meta["dirty"], bool)

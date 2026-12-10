"""Evaluation criteria and run metadata of `ksp_sim.rl`. No TensorFlow needed."""

import os
import tempfile
import math
import unittest

from ksp_sim.rl.evaluate import is_on_target, is_stable_orbit
from ksp_sim.rl.train import _git_meta
from tests.helpers import KERBIN, MU, R_K, TARGET_ALT, make_ship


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


def orbit(ra_alt_m, rp_alt_m):
    """A ship at periapsis of the orbit with these apoapsis and periapsis altitudes."""
    ra, rp = R_K + ra_alt_m, R_K + rp_alt_m
    v_peri = math.sqrt(MU * (2.0 / rp - 2.0 / (ra + rp)))
    return ship_at(rp_alt_m, v_peri / KERBIN.orbital_velocity_mps(altitude_m=rp_alt_m))


class TestOnTarget(unittest.TestCase):
    """Gate 0a counts orbits with both apsides within 5 km of the target, not stable ones (#36)."""

    def test_stable_orbit_far_above_the_target_is_not_on_target(self):
        """Taper seed 2 in #27 flew 8/8 "stable" orbits at 119-200 km periapsis."""
        ship = ship_at(120.0e3, 1.0)
        self.assertTrue(is_stable_orbit(ship, KERBIN))
        self.assertFalse(is_on_target(ship, KERBIN, TARGET_ALT))

    def test_orbit_inside_the_band_is_on_target(self):
        ship = orbit(75.5e3, 74.6e3)
        self.assertAlmostEqual(ship.r_apoapsis - R_K, 75.5e3, delta=1.0)
        self.assertAlmostEqual(ship.r_periapsis - R_K, 74.6e3, delta=1.0)
        self.assertTrue(is_stable_orbit(ship, KERBIN))
        self.assertTrue(is_on_target(ship, KERBIN, TARGET_ALT))

    def test_both_apsides_are_checked(self):
        """The periapsis on target is not enough: the apoapsis 6 km out misses the band."""
        ship = orbit(81.0e3, 75.0e3)
        self.assertTrue(is_stable_orbit(ship, KERBIN))
        self.assertFalse(is_on_target(ship, KERBIN, TARGET_ALT))

    def test_band_edge_and_width(self):
        self.assertTrue(is_on_target(orbit(79.9e3, 75.0e3), KERBIN, TARGET_ALT))
        self.assertFalse(is_on_target(orbit(80.1e3, 75.0e3), KERBIN, TARGET_ALT))
        self.assertTrue(is_on_target(ship_at(120.0e3, 1.0), KERBIN, TARGET_ALT, band_m=50.0e3))

    def test_an_orbit_that_is_not_stable_is_never_on_target(self):
        """Inside the band by distance, but crashed: stability comes first."""
        ship = ship_at(75.0e3, 1.0)
        ship.crashed = True
        self.assertFalse(is_on_target(ship, KERBIN, TARGET_ALT))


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

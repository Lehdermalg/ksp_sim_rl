"""Math helpers, planet model, force model."""

import math
import unittest

import numpy as np

from ksp_sim.mathutil import Point, cross2d, normalize
from ksp_sim.physics import drag_mps2
from tests.helpers import KERBIN, MU, R_K, TARGET_ALT


class TestMath(unittest.TestCase):
    def test_normalize_unit_length(self):
        v = normalize(np.array([3.0, 4.0]))
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=12)
        np.testing.assert_allclose(v, [0.6, 0.8])

    def test_normalize_zero_vector_is_safe(self):
        np.testing.assert_allclose(normalize(np.array([0.0, 0.0])), [0.0, 0.0])

    def test_cross2d(self):
        self.assertAlmostEqual(cross2d([1.0, 0.0], [0.0, 1.0]), 1.0)
        self.assertAlmostEqual(cross2d([0.0, 1.0], [1.0, 0.0]), -1.0)
        self.assertAlmostEqual(cross2d([2.0, 3.0], [4.0, 6.0]), 0.0)

    def test_point_addition_does_not_mutate(self):
        """v18: Point.__add__ modified self in place and returned it."""
        a, b = Point(1.0, 2.0), Point(3.0, 4.0)
        c = a + b
        self.assertEqual(a, Point(1.0, 2.0))
        self.assertEqual(c, Point(4.0, 6.0))


class TestPlanet(unittest.TestCase):
    def test_surface_gravity(self):
        self.assertAlmostEqual(KERBIN.g, 9.81, delta=0.02)

    def test_gravity_falls_with_altitude(self):
        self.assertGreater(KERBIN.gravitational_acceleration(0.0), KERBIN.gravitational_acceleration(100e3))

    def test_air_density_profile(self):
        self.assertAlmostEqual(KERBIN.air_density_kgpm3(0.0), KERBIN.pressure_p1, places=6)
        alts = np.arange(0, KERBIN.altitude_cutoff_m, 2000.0)
        rho = [KERBIN.air_density_kgpm3(a) for a in alts]
        self.assertTrue(all(x > y for x, y in zip(rho, rho[1:])), "density must decrease with altitude")
        self.assertEqual(KERBIN.air_density_kgpm3(KERBIN.altitude_cutoff_m + 1.0), 0.0)

    def test_orbital_velocity_matches_vis_viva(self):
        v = KERBIN.orbital_velocity_mps(TARGET_ALT)
        self.assertAlmostEqual(v, math.sqrt(MU / (R_K + TARGET_ALT)), places=6)
        self.assertAlmostEqual(v, 2287.4, delta=1.0)


class TestPhysics(unittest.TestCase):
    def test_drag_formula(self):
        expected = 0.5 * 1.225 * 100.0 ** 2 * 0.2 * 5.0 / 1000.0
        self.assertAlmostEqual(drag_mps2(1.225, 100.0, 0.2, 5.0, 1000.0), expected, places=9)

    def test_no_drag_in_vacuum(self):
        self.assertEqual(drag_mps2(0.0, 2000.0, 0.2, 5.0, 1000.0), 0.0)

    def test_zero_mass_is_safe(self):
        self.assertEqual(drag_mps2(1.225, 100.0, 0.2, 5.0, 0.0), 0.0)

"""Ship parts."""

import math
import unittest
from copy import deepcopy

from ksp_sim.constants import liquid_fuel_density_kgpu, oxidizer_density_kgpu
from ksp_sim.parts import FuelTank, RadialSize, engine_boar, ft_Jumbo_64
from tests.helpers import KERBIN


class TestParts(unittest.TestCase):
    def test_tank_rejects_overfill(self):
        with self.assertRaises(ValueError):
            FuelTank(name="bad", mass_kg=1.0, lf_u=10, ox_u=0, lf_u_cap=5, ox_u_cap=0, size=RadialSize.S2_Sm)

    def test_tank_mass_includes_fuel(self):
        t = deepcopy(ft_Jumbo_64)
        self.assertAlmostEqual(
            t.total_mass_kg,
            t.mass_kg + t.lf_u * liquid_fuel_density_kgpu + t.ox_u * oxidizer_density_kgpu,
        )

    def test_cross_section_uses_radius_not_diameter(self):
        """v18: pi * diameter**2, i.e. 4x too much frontal area."""
        p = deepcopy(ft_Jumbo_64)  # 2.5 m diameter
        self.assertAlmostEqual(p.cross_section_m2, math.pi * 1.25 ** 2, places=9)

    def test_thrust_interpolates_with_density(self):
        e = deepcopy(engine_boar)
        self.assertAlmostEqual(e.thrust_n(0.0), e.thrust_vac_n, places=3)
        self.assertAlmostEqual(e.thrust_n(KERBIN.pressure_p1), e.thrust_asl_n, places=3)
        mid = e.thrust_n(KERBIN.pressure_p1 / 2.0)
        self.assertTrue(e.thrust_asl_n < mid < e.thrust_vac_n)

"""The simulator's speed-ups must not change a single result. `norm2` replaces
`np.linalg.norm`; the rocket keeps its part lists, mass totals, gravity and air density between
steps until something they depend on changes. These tests check each cache is refreshed when
it must be. `tools/trajectory_fingerprint.py` compares whole episodes between two trees."""

import unittest
from copy import deepcopy

import numpy as np

from ksp_sim.mathutil import norm2
from ksp_sim.parts import FuelTank
from tests.helpers import KERBIN, R_K, TARGET_ALT, make_ship


class TestNorm2(unittest.TestCase):
    def test_bit_identical_to_numpy(self):
        rng = np.random.default_rng(3)
        for scale in (1e-9, 1.0, 7.5e5, 1e12):
            for n in (2, 3):
                for _ in range(500):
                    v = rng.normal(size=n) * scale
                    self.assertEqual(norm2(v), float(np.linalg.norm(v)))

    def test_other_inputs_as_numpy_does(self):
        for v in ([3, 4], np.array([3, 4]), np.array([0.0, 0.0]), [1e-300, 1e-300],
                  np.array([600000.0, 75000.0], dtype=np.float32)):
            self.assertEqual(norm2(v), float(np.linalg.norm(v)))


class TestRocketCaches(unittest.TestCase):
    def fresh_totals(self, ship):
        tanks = [p for p in ship.part_list if isinstance(p, FuelTank)]
        lf = sum(t.lf_u for t in tanks)
        return lf, ship.mass_kg + sum(p.total_mass_kg for p in ship.part_list)

    def test_masses_follow_a_tank_set_directly(self):
        ship = make_ship()
        tank = ship.fuel_tank_list[0]
        tank.lf_u = tank.lf_u / 2.0
        ship.calculate_properties(planet=KERBIN)
        self.assertEqual((ship.total_lf_u, ship.total_mass_kg), self.fresh_totals(ship))

    def test_masses_follow_a_part_mass_change(self):
        ship = make_ship()
        ship.part_list[0].mass_kg += 1000.0
        ship.calculate_properties(planet=KERBIN)
        self.assertEqual(ship.total_mass_kg, self.fresh_totals(ship)[1])

    def test_masses_and_lists_follow_a_replaced_part_list(self):
        ship = make_ship()
        n_engines = len(ship.engine_list)
        engines = ship.engine_list  # the Twin Boar carries fuel: an engine and a tank
        kept_tank = next(t for t in ship.fuel_tank_list if t not in engines)
        ship.part_list = [p for p in ship.part_list if p in engines or p is kept_tank]
        ship.calculate_properties(planet=KERBIN)
        self.assertEqual(len(ship.fuel_tank_list), n_engines + 1)
        self.assertEqual(len(ship.engine_list), n_engines)
        self.assertEqual((ship.total_lf_u, ship.total_mass_kg), self.fresh_totals(ship))

    def test_masses_follow_a_burn(self):
        ship = make_ship()
        before = ship.total_mass_kg
        ship.throttle = 100.0
        for _ in range(5):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
        self.assertLess(ship.total_mass_kg, before)
        self.assertEqual((ship.total_lf_u, ship.total_mass_kg), self.fresh_totals(ship))

    def test_gravity_and_density_follow_altitude_and_planet(self):
        ship = make_ship()
        ship.position_m = np.array([R_K + 30.0e3, 0.0])
        ship.calculate_properties(planet=KERBIN)
        self.assertEqual(ship.current_experienced_gravity_mps2, KERBIN.gravitational_acceleration(30.0e3))
        self.assertEqual(ship.current_experienced_air_density, KERBIN.air_density_kgpm3(30.0e3))
        heavier = deepcopy(KERBIN)
        heavier.mass_kg *= 2.0
        ship.calculate_properties(planet=heavier)  # same altitude, another planet
        self.assertEqual(ship.current_experienced_gravity_mps2, heavier.gravitational_acceleration(30.0e3))

    def test_a_deep_copy_keeps_its_own_tanks(self):
        ship = make_ship()
        twin = deepcopy(ship)
        twin.fuel_tank_list[0].lf_u = 0.0
        twin.calculate_properties(planet=KERBIN)
        ship.calculate_properties(planet=KERBIN)
        self.assertEqual((twin.total_lf_u, twin.total_mass_kg), self.fresh_totals(twin))
        self.assertEqual((ship.total_lf_u, ship.total_mass_kg), self.fresh_totals(ship))
        self.assertNotEqual(twin.total_lf_u, ship.total_lf_u)


if __name__ == "__main__":
    unittest.main()

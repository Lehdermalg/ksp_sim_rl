"""The simulator's speed-ups must not change a single result. `norm2` replaces
`np.linalg.norm`; the rocket keeps its part lists, mass totals, gravity and air density between
steps until something they depend on changes. These tests check each cache is refreshed when
it must be. `tools/trajectory_fingerprint.py` compares whole episodes between two trees."""

import pickle
import unittest
from copy import deepcopy

import numpy as np

from ksp_sim.constants import liquid_fuel_density_kgpu, oxidizer_density_kgpu
from ksp_sim.mathutil import norm2
from ksp_sim.parts import FuelTank, RocketMotor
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

    def test_staging_drops_a_dry_stage_and_every_cache_follows(self):
        """The frozen vehicle drops nothing, so the fingerprint never stages. Here the X200-32s
        are their own stage, flagged `jettison_when_empty`; a burn drains them first and
        `jettison_empty_stages`, called by the integrator, drops them."""
        ship = make_ship()
        x200s = ship.part_list[-3:]  # make_ship: 3 Twin Boars, 6 Jumbo-64s, 3 X200-32s
        for p in ship.part_list:
            p.stage, p.jettison_when_empty = (2, True) if p in x200s else ((0 if isinstance(p, RocketMotor) else 1), False)
        ship.calculate_properties(planet=KERBIN)
        n_parts, n_engines, n_tanks = len(ship.part_list), len(ship.engine_list), len(ship.fuel_tank_list)
        ship.throttle = 100.0
        for _ in range(3000):
            ship.make_force_iteration(dt=0.5, planet=KERBIN)
            if len(ship.part_list) < n_parts or ship.crashed:
                break
        self.assertFalse(ship.crashed)
        self.assertEqual(len(ship.part_list), n_parts - 3)
        self.assertFalse(any(p in ship.part_list for p in x200s))
        self.assertEqual(ship.staged_mass_kg, sum(t.mass_kg for t in x200s))
        # one more step after staging, then every list and total against a fresh recompute
        ship.make_force_iteration(dt=0.5, planet=KERBIN)
        engines = [p for p in ship.part_list if isinstance(p, RocketMotor)]
        tanks = [p for p in ship.part_list if isinstance(p, FuelTank)]
        self.assertEqual((ship.engine_list, ship.fuel_tank_list), (engines, tanks))
        self.assertEqual((len(engines), len(tanks)), (n_engines, n_tanks - 3))
        lf, ox = sum(t.lf_u for t in tanks), sum(t.ox_u for t in tanks)
        total = ship.mass_kg + sum(p.total_mass_kg for p in ship.part_list)
        fuel = lf * liquid_fuel_density_kgpu + ox * oxidizer_density_kgpu
        self.assertEqual((ship.total_lf_u, ship.total_ox_u, ship.total_mass_kg), (lf, ox, total))
        self.assertEqual(ship.total_fuel_mass_kg, fuel)
        self.assertEqual(ship.total_dry_mass_kg, total - fuel)

    def test_staging_on_a_coasting_step_recomputes_the_masses(self):
        """A stage dropped on a step that burns nothing: the mass-state version does not move,
        so only the replaced `part_list` tells the totals to be summed again."""
        ship = make_ship()
        x200s = ship.part_list[-3:]
        for t in x200s:
            t.stage, t.jettison_when_empty = 2, True
            t.lf_u, t.ox_u = 0.0, 0.0
        ship.calculate_properties(planet=KERBIN)  # summed with the dry tanks still aboard
        with_them = ship.total_mass_kg
        ship.throttle = 0.0
        ship.make_force_iteration(dt=1.0, planet=KERBIN)  # jettison_empty_stages drops them
        self.assertEqual(len(ship.part_list), 9)
        self.assertEqual(ship.total_mass_kg, self.fresh_totals(ship)[1])
        self.assertEqual(ship.total_mass_kg, with_them - sum(t.mass_kg for t in x200s))

    def test_a_pickled_rocket_carries_no_caches(self):
        ship = make_ship()
        ship.calculate_properties(planet=KERBIN)
        _ = ship.engine_list
        for copy_ in (pickle.loads(pickle.dumps(ship)), deepcopy(ship)):
            for key in ("_mass_key", "_part_lists_cache", "_altitude_cache"):
                self.assertFalse(hasattr(copy_, key), key)
            copy_.calculate_properties(planet=KERBIN)
            self.assertEqual((copy_.total_lf_u, copy_.total_mass_kg), self.fresh_totals(copy_))
            self.assertEqual(copy_.total_mass_kg, ship.total_mass_kg)
        self.assertTrue(hasattr(ship, "_mass_key"))  # the original keeps its own


if __name__ == "__main__":
    unittest.main()

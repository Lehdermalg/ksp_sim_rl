"""The vehicle: state, thrust geometry, steering authority, orbital elements, integrator,
staging, launch pad."""

import math
import unittest
from copy import deepcopy

import numpy as np

from ksp_sim.environment import Environment
from ksp_sim.mathutil import normalize, wrap_pi
from ksp_sim.parts import engine_boar, ft_Jumbo_64, ft_x200_32
from ksp_sim.rocket import Rocket
from tests.helpers import KERBIN, MU, R_K, TARGET_ALT, make_ship


class TestRocketState(unittest.TestCase):
    def test_does_not_alias_caller_arrays(self):
        pos = np.array([R_K + 1000.0, 0.0])
        ship = Rocket(mass_kg=1.0, cross_section_list=[deepcopy(engine_boar)],
                      part_list=[deepcopy(engine_boar)], position_m=pos,
                      velocity_mps=np.array([0.0, 0.0]), acceleration_mps2=np.array([0.0, 0.0]), planet=KERBIN)
        ship.position_m += 5.0
        np.testing.assert_allclose(pos, [R_K + 1000.0, 0.0])

    def test_throttle_bounds(self):
        ship = make_ship()
        with self.assertRaises(ValueError):
            ship.throttle = 101.0
        with self.assertRaises(ValueError):
            ship.throttle = -1.0

    def test_zero_throttle_means_no_thrust(self):
        """v18: calculate_throttled_thrust_n returned early and left a stale value on self."""
        ship = make_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        self.assertGreater(ship.current_throttled_thrust_n, 0.0)
        ship.throttle = 0.0
        ship.calculate_properties(KERBIN)
        self.assertEqual(ship.current_throttled_thrust_n, 0.0)
        self.assertFalse(ship.engines_operational)
        ship.calculate_total_acceleration_mps2(KERBIN)
        # only gravity, pointing at the planet centre
        np.testing.assert_allclose(
            ship.acceleration_mps2, [-ship.current_experienced_gravity_mps2, 0.0], rtol=1e-9, atol=1e-9
        )

    def test_fuel_is_consumed_and_mass_drops(self):
        ship = make_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        m0, lf0 = ship.total_mass_kg, ship.total_lf_u
        ship.consume_fuel(dt=1.0)
        ship._recalculate_masses()
        self.assertLess(ship.total_lf_u, lf0)
        self.assertLess(ship.total_mass_kg, m0)
        expected_lf = sum(e.lf_consumption_ups for e in ship.engine_list)
        self.assertAlmostEqual(lf0 - ship.total_lf_u, expected_lf, delta=expected_lf * 1e-6)

    def test_fuel_never_goes_negative(self):
        ship = make_ship()
        ship.throttle = 100.0
        for _ in range(400):
            ship.calculate_properties(KERBIN)
            ship.consume_fuel(dt=10.0)
            ship._recalculate_masses()
        self.assertGreaterEqual(ship.total_lf_u, 0.0)
        self.assertGreaterEqual(ship.total_ox_u, 0.0)
        self.assertTrue(all(t.lf_u >= 0.0 and t.ox_u >= 0.0 for t in ship.fuel_tank_list))

    def test_dry_ship_produces_no_thrust(self):
        ship = make_ship()
        for t in ship.fuel_tank_list:
            t.lf_u = 0.0
            t.ox_u = 0.0
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        self.assertEqual(ship.current_total_thrust_n, 0.0)
        self.assertFalse(ship.engines_operational)

    def test_crash_does_not_destroy_bookkeeping(self):
        """v18 crash() zeroed the mass (breaking dV and the observation) and wrote to a
        misspelled `parts_list`."""
        ship = make_ship()
        ship.crash()
        self.assertTrue(ship.crashed)
        self.assertGreater(ship.total_mass_kg, 0.0)
        self.assertEqual(ship.throttle, 0.0)
        self.assertFalse(hasattr(ship, "parts_list"))
        np.testing.assert_allclose(ship.velocity_mps, [0.0, 0.0])


class TestThrustGeometry(unittest.TestCase):
    def setUp(self):
        self.ship = make_ship()  # at +x, velocity +y (counter-clockwise)

    def test_angle_zero_is_radially_out(self):
        self.ship.thrust_angle = 0.0
        np.testing.assert_allclose(self.ship.thrust_versor(KERBIN), [1.0, 0.0], atol=1e-12)

    def test_plus_90_is_prograde(self):
        self.ship.thrust_angle = math.pi / 2.0
        versor = self.ship.thrust_versor(KERBIN)
        np.testing.assert_allclose(versor, [0.0, 1.0], atol=1e-12)
        self.assertGreater(float(np.dot(versor, normalize(self.ship.velocity_mps))), 0.99)

    def test_minus_90_is_retrograde(self):
        self.ship.thrust_angle = -math.pi / 2.0
        versor = self.ship.thrust_versor(KERBIN)
        self.assertLess(float(np.dot(versor, normalize(self.ship.velocity_mps))), -0.99)

    def test_gravity_points_at_planet_centre(self):
        self.ship.throttle = 0.0
        self.ship.calculate_properties(KERBIN)
        self.ship.calculate_total_acceleration_mps2(KERBIN)
        to_centre = normalize(KERBIN.position_m - self.ship.position_m)
        self.assertGreater(float(np.dot(normalize(self.ship.acceleration_mps2), to_centre)), 0.999)


class TestInertialAttitude(unittest.TestCase):
    """#8: the integrated attitude is inertial. With no turn rate the vehicle keeps its direction
    in space while it moves round the planet, so its angle from local vertical drifts at the
    orbital rate. Until #8 a vehicle commanding zero rate turned with the local vertical for
    free (about 0.19 deg/s at 75 km)."""

    @staticmethod
    def _up_angle(ship):
        r = ship.position_m - KERBIN.position_m
        return math.atan2(float(r[1]), float(r[0]))

    def test_coasting_vehicle_keeps_its_inertial_attitude(self):
        """REGRESSION (#8)."""
        ship = make_ship()  # circular, 75 km
        ship.throttle = 0.0
        ship.thrust_angle = math.pi / 2.0  # prograde
        versor0, angle0, up0 = ship.thrust_versor(KERBIN).copy(), ship.thrust_angle, self._up_angle(ship)
        for _ in range(600):
            ship.command_pitch_rate(0.0, 1.0)
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
        swept = wrap_pi(self._up_angle(ship) - up0)
        self.assertGreater(swept, math.radians(100.0))  # the vehicle went a third of the way round
        np.testing.assert_allclose(ship.thrust_versor(KERBIN), versor0, atol=1e-12)
        self.assertAlmostEqual(wrap_pi(angle0 - ship.thrust_angle), swept, delta=1e-9)

    def test_holding_prograde_takes_the_orbital_rate(self):
        """REGRESSION (#8): prograde turns at v_t / r. Zero rate falls behind it; turning at
        that rate keeps up."""
        omega = KERBIN.orbital_velocity_mps(altitude_m=TARGET_ALT) / (R_K + TARGET_ALT)

        def off_prograde_after(seconds, rate_radps):
            ship = make_ship()
            ship.throttle = 0.0
            ship.thrust_angle = math.pi / 2.0
            ship.pitch_rate_radps = rate_radps
            for _ in range(seconds):
                ship.command_pitch_rate(rate_radps / ship.max_pitch_rate_radps, 1.0)
                ship.make_force_iteration(dt=1.0, planet=KERBIN)
            prograde = math.atan2(ship.velocity_r_fi_mps[1], ship.velocity_r_fi_mps[0])
            return math.degrees(wrap_pi(ship.thrust_angle - prograde))

        self.assertAlmostEqual(off_prograde_after(60, 0.0), -math.degrees(omega * 60.0), delta=0.1)
        self.assertAlmostEqual(off_prograde_after(60, omega), 0.0, delta=0.1)

    def test_angle_from_vertical_is_local_wherever_the_vehicle_is(self):
        ship = make_ship()
        ship.position_m = np.array([0.0, R_K + TARGET_ALT])  # a quarter of the way round
        ship.velocity_mps = np.array([-KERBIN.orbital_velocity_mps(altitude_m=TARGET_ALT), 0.0])
        ship.thrust_angle = 0.0
        np.testing.assert_allclose(ship.thrust_versor(KERBIN), [0.0, 1.0], atol=1e-12)  # radially out
        ship.thrust_angle = math.pi / 2.0
        np.testing.assert_allclose(ship.thrust_versor(KERBIN), [-1.0, 0.0], atol=1e-12)  # prograde
        self.assertAlmostEqual(ship.thrust_angle, math.pi / 2.0, delta=1e-12)


class TestSteeringAuthority(unittest.TestCase):
    def test_gimbal_torque_needs_running_engines(self):
        ship = make_ship()
        ship.throttle = 0.0
        ship.calculate_properties(KERBIN)
        self.assertEqual(ship.gimbal_torque_nm, 0.0)
        # reaction wheels still work with the engines off, or you could never turn to burn
        self.assertGreater(ship.control_torque_nm, 0.0)
        self.assertGreater(ship.max_pitch_accel_radps2, 0.0)

    def test_throttle_buys_steering_authority(self):
        ship = make_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        full = ship.max_pitch_accel_radps2
        ship.throttle = 20.0
        ship.calculate_properties(KERBIN)
        part = ship.max_pitch_accel_radps2
        ship.throttle = 0.0
        ship.calculate_properties(KERBIN)
        self.assertGreater(full, part)
        self.assertGreater(part, ship.max_pitch_accel_radps2)

    def test_gimbal_matches_hand_calculation(self):
        ship = make_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        expected = (
            ship.current_throttled_thrust_n
            * math.sin(math.radians(1.5))          # Twin Boar gimbal range
            * ship.vehicle_length_m / 2.0
        )
        self.assertAlmostEqual(ship.gimbal_torque_nm, expected, delta=expected * 1e-9)

    def test_engine_without_gimbal_contributes_nothing(self):
        ship = make_ship()
        for e in ship.engine_list:
            e.gimbal_range_deg = 0.0
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        self.assertEqual(ship.gimbal_torque_nm, 0.0)

    def test_vehicle_gets_nimbler_as_it_empties(self):
        """Inertia falls with propellant, so the same torque turns it faster."""
        ship = make_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        heavy_inertia = ship.moment_of_inertia_kgm2
        heavy_accel = ship.max_pitch_accel_radps2
        for _ in range(60):
            ship.calculate_properties(KERBIN)
            ship.consume_fuel(dt=1.0)
            ship._recalculate_masses()
        ship.calculate_properties(KERBIN)
        self.assertLess(ship.moment_of_inertia_kgm2, heavy_inertia)
        self.assertGreater(ship.max_pitch_accel_radps2, heavy_accel)

    def test_authority_is_enough_to_turn_in_useful_time(self):
        """A vehicle that cannot point prograde inside an episode cannot fly the mission --
        which is exactly what killed v18 (9000 steps to turn 90 deg)."""
        ship = make_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        turned, dt = 0.0, 1.0
        for step in range(400):
            ship.calculate_properties(KERBIN)
            ship.command_pitch_rate(1.0, dt)
            turned = step * dt
            if ship.thrust_angle >= math.pi / 2:
                break
        self.assertGreaterEqual(ship.thrust_angle, math.pi / 2, "cannot reach prograde at all")
        self.assertLess(turned, 120.0, f"took {turned:.0f} s to pitch 90 deg")


class TestOrbitalElements(unittest.TestCase):
    def test_circular_orbit(self):
        ship = make_ship(v_factor=1.0)
        ship.calculate_ra_rp(KERBIN)
        r = R_K + TARGET_ALT
        self.assertAlmostEqual(ship.r_apoapsis, r, delta=1.0)
        self.assertAlmostEqual(ship.r_periapsis, r, delta=1.0)
        self.assertAlmostEqual(ship.eccentricity, 0.0, delta=1e-9)

    def test_periapsis_is_positive_for_bound_orbits(self):
        """REGRESSION (v18): r_periapsis was a*(e-1), negative for every bound orbit, which
        pinned orbital_reward to a constant -0.02."""
        for vf in [0.80, 0.90, 0.95, 1.0, 1.05, 1.10, 1.20]:
            ship = make_ship(v_factor=vf)
            ship.calculate_ra_rp(KERBIN)
            self.assertGreater(ship.r_periapsis, 0.0, f"v_factor={vf}")
            self.assertLessEqual(ship.r_periapsis, ship.r_apoapsis + 1e-6, f"v_factor={vf}")

    def test_matches_vis_viva(self):
        for vf in [0.85, 1.0, 1.15]:
            ship = make_ship(v_factor=vf)
            ship.calculate_ra_rp(KERBIN)
            r = R_K + TARGET_ALT
            v = KERBIN.orbital_velocity_mps(TARGET_ALT) * vf
            a_expected = 1.0 / (2.0 / r - v * v / MU)
            self.assertAlmostEqual(ship.semi_major_axis_m / a_expected, 1.0, places=9)
            self.assertAlmostEqual((ship.r_apoapsis + ship.r_periapsis) / 2.0 / a_expected, 1.0, places=9)

    def test_slow_start_is_suborbital(self):
        ship = make_ship(v_factor=0.8)
        ship.calculate_ra_rp(KERBIN)
        self.assertLess(ship.r_periapsis, R_K, "0.8 * v_circ must put periapsis inside the planet")
        self.assertAlmostEqual(ship.r_apoapsis, R_K + TARGET_ALT, delta=100.0)

    def test_escape_trajectory(self):
        ship = make_ship(v_factor=1.6)  # > sqrt(2)*... actually hyperbolic
        ship.calculate_ra_rp(KERBIN)
        self.assertGreaterEqual(ship.eccentricity, 1.0)
        self.assertFalse(np.isfinite(ship.r_apoapsis))


class TestIntegrator(unittest.TestCase):
    def test_circular_orbit_is_stable(self):
        ship = make_ship(v_factor=1.0)
        ship.throttle = 0.0
        r0 = float(np.linalg.norm(ship.position_m))
        for _ in range(1200):  # ~2/3 of an orbit at dt=1
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
        r1 = float(np.linalg.norm(ship.position_m))
        self.assertFalse(ship.crashed)
        self.assertLess(abs(r1 - r0) / r0, 5e-3, "integrator drift too large at dt=1")
        self.assertLess(ship.eccentricity, 5e-3)

    def test_circular_orbit_looks_circular_at_every_step(self):
        """REGRESSION (#17): semi-implicit Euler stored the velocity half a step ahead of the
        position, so a perfectly circular orbit at the training dt = 1 s read as e up to
        3.4e-3 with a radial velocity of up to 7.75 m/s. Position and velocity must refer to
        the same instant: the remaining error is O(dt^2)."""
        ship = make_ship(v_factor=1.0)
        ship.throttle = 0.0
        r0 = R_K + TARGET_ALT
        period_s = 2.0 * math.pi * math.sqrt(r0 ** 3 / MU)
        e_max = vr_max = 0.0
        for _ in range(int(period_s) + 1):  # one full orbit at dt = 1
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
            e_max = max(e_max, ship.eccentricity)
            vr_max = max(vr_max, abs(ship.velocity_r_fi_mps[0]))
        self.assertFalse(ship.crashed)
        self.assertLess(e_max, 1e-5, "apparent eccentricity of a circular orbit")
        self.assertLess(vr_max, 0.05, "apparent radial velocity [m/s] of a circular orbit")

    def test_powered_flight_converges_at_second_order(self):
        """REGRESSION (review of #20): drawing the whole step's propellant before the first
        half-kick gave both halves the end-of-step mass, a first-order error in the thrust
        acceleration. A 60 s full-throttle prograde burn at dt = 1 s ended 3.11 m/s away from
        the same burn at dt = 0.01 s."""
        def burn(dt):
            ship = make_ship(v_factor=0.8)
            ship.throttle = 100.0
            ship.thrust_angle = math.pi / 2.0
            for _ in range(int(round(60.0 / dt))):
                ship.make_force_iteration(dt=dt, planet=KERBIN)
            self.assertFalse(ship.crashed)
            return ship.velocity_mps.copy()

        gap = float(np.linalg.norm(burn(1.0) - burn(0.01)))
        self.assertLess(gap, 0.1, "velocity after a 60 s burn, dt = 1 s against dt = 0.01 s [m/s]")

    def test_specific_energy_is_conserved_without_thrust(self):
        # start high enough that the periapsis clears the atmosphere, or drag (correctly)
        # removes energy and the test measures the wrong thing
        ship = make_ship(alt_m=300.0e3, v_factor=0.98)
        ship.throttle = 0.0

        def energy(s):
            r = float(np.linalg.norm(s.position_m))
            v = s.norm_velocity_mps
            return 0.5 * v * v - MU / r

        e0 = energy(ship)
        for _ in range(600):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
        self.assertFalse(ship.crashed)
        self.assertGreater(ship.r_periapsis, KERBIN.radius_m + KERBIN.altitude_cutoff_m)
        self.assertLess(abs(energy(ship) - e0) / abs(e0), 1e-3)

    def test_prograde_burn_raises_periapsis(self):
        ship = make_ship(v_factor=0.8)
        ship.throttle = 100.0
        ship.thrust_angle = math.pi / 2.0
        ship.calculate_ra_rp(KERBIN)
        rp0 = ship.r_periapsis
        for _ in range(20):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
        self.assertGreater(ship.r_periapsis, rp0 + 1000.0)

    def test_retrograde_burn_lowers_apoapsis(self):
        ship = make_ship(v_factor=1.15)
        ship.throttle = 100.0
        ship.thrust_angle = -math.pi / 2.0
        ship.calculate_ra_rp(KERBIN)
        ra0 = ship.r_apoapsis
        for _ in range(20):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
        self.assertLess(ship.r_apoapsis, ra0 - 1000.0)

    def test_falls_to_the_ground_and_crashes(self):
        ship = make_ship(alt_m=10.0e3, v_factor=0.0)
        ship.throttle = 0.0
        for _ in range(400):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
            if ship.crashed:
                break
        self.assertTrue(ship.crashed)


class TestStaging(unittest.TestCase):
    def _staged_ship(self):
        engines = [deepcopy(engine_boar) for _ in range(3)]
        for e in engines:
            e.stage, e.jettison_when_empty = 0, False
        jumbos = [deepcopy(ft_Jumbo_64) for _ in range(6)]
        for t in jumbos:
            t.stage, t.jettison_when_empty = 1, True
        x200s = [deepcopy(ft_x200_32) for _ in range(3)]
        for t in x200s:
            t.stage, t.jettison_when_empty = 2, True
        r = R_K + TARGET_ALT
        return Rocket(mass_kg=10.0e3, cross_section_list=list(engines), part_list=engines + jumbos + x200s,
                      position_m=np.array([r, 0.0]),
                      velocity_mps=np.array([0.0, KERBIN.orbital_velocity_mps(TARGET_ALT)]),
                      acceleration_mps2=np.array([0.0, 0.0]), planet=KERBIN)

    def test_highest_stage_drains_first(self):
        """v18 drained every tank proportionally, so nothing could ever be staged away."""
        ship = self._staged_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        ship.consume_fuel(dt=1.0)
        drained_top = sum(t.lf_u for t in ship.fuel_tank_list if t.stage == 2)
        untouched_bottom = sum(t.lf_u for t in ship.fuel_tank_list if t.stage == 0)
        self.assertLess(drained_top, 3 * ft_x200_32.lf_u)
        self.assertAlmostEqual(untouched_bottom, 3 * engine_boar.lf_u_cap, delta=1e-6)

    def test_empty_stage_is_jettisoned(self):
        ship = self._staged_ship()
        ship.throttle = 100.0
        m0 = ship.total_mass_kg
        n0 = len(ship.part_list)
        for _ in range(600):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
            if ship.crashed or not any(t.stage == 2 for t in ship.fuel_tank_list):
                break
        self.assertLess(len(ship.part_list), n0, "dry stage was never dropped")
        self.assertGreater(ship.staged_mass_kg, 0.0)
        self.assertLess(ship.total_mass_kg, m0)

    def test_engines_are_never_jettisoned(self):
        ship = self._staged_ship()
        ship.throttle = 100.0
        for _ in range(900):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
            if ship.crashed:
                break
        self.assertEqual(len(ship.engine_list), 3)

    def test_staging_improves_remaining_dv(self):
        """The whole point of the build: dead tankage goes overboard."""
        ship = self._staged_ship()
        ship.throttle = 100.0
        ship.calculate_properties(KERBIN)
        for _ in range(400):
            ship.make_force_iteration(dt=1.0, planet=KERBIN)
            if ship.crashed:
                break
        self.assertGreater(ship.staged_mass_kg, 0.0)
        # dry mass must have fallen by exactly the jettisoned tankage
        self.assertAlmostEqual(
            ship.total_dry_mass_kg,
            10.0e3 + sum(p.mass_kg for p in ship.part_list),
            delta=1.0,
        )


class TestDeltaVSpent(unittest.TestCase):
    """`dv_spent_mps` is the thrust acceleration the integrator applied, summed over both
    half-kicks of every step (#42). It is checked here against the rocket equation, computed from
    the masses alone, with the exhaust velocity taken from the engine's vacuum thrust over its
    mass flow. The burns are at 300 km, out of the air, so the engines run at vacuum thrust."""

    @staticmethod
    def _exhaust_velocity():
        from ksp_sim.constants import liquid_fuel_density_kgpu, oxidizer_density_kgpu
        flow_kgps = (engine_boar.lf_consumption_ups * liquid_fuel_density_kgpu
                     + engine_boar.ox_consumption_ups * oxidizer_density_kgpu)
        return engine_boar.thrust_vac_n / flow_kgps

    @staticmethod
    def _burn(ship, seconds, dt=1.0):
        ship.throttle = 100.0
        ship.thrust_angle = math.pi / 2  # prograde
        masses = []
        for _ in range(int(round(seconds / dt))):
            ship.make_force_iteration(dt=dt, planet=KERBIN)
            masses.append((ship.total_mass_kg, ship.staged_mass_kg))
        return masses

    def test_matches_the_rocket_equation_without_staging(self):
        ship = make_ship(alt_m=300.0e3)
        m0, dv_left0 = ship.total_mass_kg, ship.dv_remaining_mps(KERBIN)
        self._burn(ship, 60.0)
        expected = self._exhaust_velocity() * math.log(m0 / ship.total_mass_kg)
        self.assertAlmostEqual(ship.dv_spent_mps / expected, 1.0, delta=1e-4)
        # with nothing dropped, the difference of dV left agrees too (#42)
        self.assertAlmostEqual(ship.dv_spent_mps / (dv_left0 - ship.dv_remaining_mps(KERBIN)), 1.0, delta=1e-4)

    def test_dv_left_is_the_rocket_equation(self):
        """REGRESSION (#48): `dv_remaining_mps` took Isp times the planet's surface gravity
        (Kerbin's 9.8103 m/s^2), but Isp is defined with standard gravity, 9.80665 m/s^2. The
        engine's own thrust over mass flow implies 9.8065. So dV left read 0.0375 % high: 1.9 m/s
        on the full 5122, 0.6 m/s on the mission's 1622 left."""
        ship = make_ship(alt_m=300.0e3)
        expected = self._exhaust_velocity() * math.log(ship.total_mass_kg / ship.total_dry_mass_kg)
        self.assertAlmostEqual(ship.dv_remaining_mps(KERBIN) / expected, 1.0, delta=1e-4)

    def test_counts_what_a_dropped_stage_burned(self):
        """REGRESSION (#42): `initial dV - dv_remaining_mps` loses the propellant a dropped stage
        burned, because dropping its tanks lowers the dry mass and raises `dv_remaining_mps`.
        On the scripted controller it read 252.9 m/s where 461.2 m/s were spent."""
        ship = make_ship(alt_m=300.0e3)
        for p in ship.part_list:
            if p.name == ft_x200_32.name:
                p.stage, p.jettison_when_empty = 2, True
            elif p.name == ft_Jumbo_64.name:
                p.stage, p.jettison_when_empty = 1, False
            else:
                p.stage = 0
        m0, dv_left0 = ship.total_mass_kg, ship.dv_remaining_mps(KERBIN)
        masses = self._burn(ship, 60.0)
        k = next(i for i, (_, staged) in enumerate(masses) if staged > 0.0)
        dropped = masses[k][1]
        m_before_drop = masses[k][0] + dropped
        expected = self._exhaust_velocity() * (math.log(m0 / m_before_drop)
                                               + math.log(masses[k][0] / ship.total_mass_kg))
        self.assertAlmostEqual(ship.dv_spent_mps / expected, 1.0, delta=1e-3)
        undercount = 1.0 - (dv_left0 - ship.dv_remaining_mps(KERBIN)) / ship.dv_spent_mps
        self.assertGreater(undercount, 0.10)


class TestLaunchPad(unittest.TestCase):
    def test_pad_holds_the_vehicle_with_engines_off(self):
        """Without a launch clamp a surface start 'crashes' on step 1 whenever thrust < weight."""
        env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                          dt=1.0, max_steps=10, seed=0)
        self.assertFalse(env.ship.launched)
        for _ in range(20):
            env.ship.make_force_iteration(dt=1.0, planet=env.planet)
        self.assertFalse(env.ship.crashed)
        self.assertAlmostEqual(env.ship.current_alt_m, 0.0, delta=1.0)

    def test_full_throttle_lifts_off(self):
        env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                          dt=1.0, max_steps=10, seed=0)
        env.ship.throttle = 100.0
        for _ in range(20):
            env.ship.make_force_iteration(dt=1.0, planet=env.planet)
        self.assertTrue(env.ship.launched)
        self.assertGreater(env.ship.current_alt_m, 50.0)
        self.assertFalse(env.ship.crashed)

    def test_falling_back_onto_the_pad_is_a_crash(self):
        env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                          dt=1.0, max_steps=10, seed=0)
        env.ship.throttle = 100.0
        for _ in range(12):
            env.ship.make_force_iteration(dt=1.0, planet=env.planet)
        self.assertTrue(env.ship.launched)
        env.ship.throttle = 0.0
        for _ in range(400):
            env.ship.make_force_iteration(dt=1.0, planet=env.planet)
            if env.ship.crashed:
                break
        self.assertTrue(env.ship.crashed)

    def test_launch_vehicle_has_liftoff_twr_above_one(self):
        """Sanity on the build itself: it must be able to leave the pad."""
        env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                          dt=1.0, max_steps=10, seed=0)
        env.ship.throttle = 100.0
        env.ship.calculate_properties(env.planet)
        self.assertGreater(env.ship.current_throttled_twr_u, 1.0)
        self.assertGreater(env.ship.initial_dv_mps, 3000.0)

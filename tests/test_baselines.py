"""Scripted controllers: proof that the simulator can fly each task."""

import math
import unittest

import numpy as np

from ksp_sim.baselines import (pitch_rate_towards, run_scripted_episode, run_scripted_mission,
                               scripted_action, scripted_mission_action)
from ksp_sim.controls import action_to_controls
from ksp_sim.environment import Environment
from ksp_sim.mathutil import wrap_pi
from ksp_sim.rl.evaluate import HARDEST, is_on_target
from tests.helpers import KERBIN, R_K, TARGET_ALT, make_ship


class TestScriptedMission(unittest.TestCase):
    """The vehicle is built for one job: put its payload into low Kerbin orbit. These assert
    the whole mission is flyable with the delta-control model, from the pad."""

    ORBIT = None

    def _mission(self):
        if TestScriptedMission.ORBIT is None:
            TestScriptedMission.ORBIT = run_scripted_mission(dt=0.5, max_steps=5000, verbose=False)
        return TestScriptedMission.ORBIT

    def test_mission_survives(self):
        env = self._mission()
        self.assertFalse(env.ship.crashed)

    def test_mission_reaches_a_stable_orbit(self):
        """Periapsis must clear the atmosphere, or the orbit decays and the payload is lost.
        A previous mission controller ended at 8.7 km periapsis and passed a naive check."""
        env = self._mission()
        self.assertGreater(
            env.ship.r_periapsis, KERBIN.radius_m + KERBIN.altitude_cutoff_m,
            "periapsis inside the atmosphere: this orbit decays",
        )
        self.assertLess(env.ship.eccentricity, 0.05)

    def test_mission_does_not_burn_itself_dry(self):
        """The payload has to arrive with margin. Regression: the controller used to keep
        thrashing inside the dead-band and burn all 2700 m/s of remaining dV."""
        env = self._mission()
        self.assertGreater(env.ship.dv_remaining_mps(env.planet), 500.0)

    def test_orbit_is_held_not_just_reached(self):
        """Reaching orbit is not enough if the controller then wrecks it."""
        env = self._mission()
        self.assertLess(abs(env.ship.current_alt_m - env.target_alt_m) / env.target_alt_m, 0.15)

    FLIGHTS = {}

    def _flight(self, dt=0.5):
        """The same mission for 2500 s, stepped here so every step's throttle is seen: the
        recorded table samples every 5 s and misses 0.5 s burns."""
        if dt not in TestScriptedMission.FLIGHTS:
            steps = int(round(2500.0 / dt))
            env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                              dt=dt, max_steps=steps, seed=0)
            ship, planet = env.ship, env.planet
            in_orbit, burns, was_on = False, 0, False
            for _ in range(steps):
                throttle, pitch_rate = action_to_controls(
                    scripted_mission_action(ship, planet, env.target_alt_m, env.dt))
                in_orbit = in_orbit or (np.isfinite(ship.r_periapsis) and ship.r_periapsis
                                        > planet.radius_m + planet.altitude_cutoff_m)
                if in_orbit and throttle > 0.0 and not was_on:
                    burns += 1
                was_on = throttle > 0.0
                ship.throttle = throttle
                ship.command_pitch_rate(pitch_rate, env.dt)
                ship.make_force_iteration(dt=env.dt, planet=planet)
                if ship.crashed:
                    break
            TestScriptedMission.FLIGHTS[dt] = (ship, burns)
        return TestScriptedMission.FLIGHTS[dt]

    def test_few_correction_burns_once_in_orbit(self):
        """REGRESSION (#18): after the periapsis cleared the atmosphere, the velocity-matching
        law fired 11 short, mostly radial burns in 2500 s. Its radial term asks for 0.02 m/s per
        metre off target, so 70 m of altitude plus the orbit's own ~1 m/s of radial velocity
        crossed the 2 m/s dead-band once per orbit. Apsis trims need one burn per apsis."""
        ship, burns = self._flight()
        self.assertFalse(ship.crashed)
        self.assertLessEqual(burns, 2, "correction burns after the periapsis cleared the atmosphere")

    def test_orbit_is_on_target(self):
        """Both apsides within 0.5 km of the 75 km target. The velocity law ended at
        75.76/74.96 km."""
        ship, _ = self._flight()
        r_target = KERBIN.radius_m + TARGET_ALT
        self.assertLess(abs(ship.r_apoapsis - r_target), 500.0, "apoapsis off target [m]")
        self.assertLess(abs(ship.r_periapsis - r_target), 500.0, "periapsis off target [m]")

    def test_mission_at_dt_1(self):
        """REGRESSION (#22): at dt = 1 the proportional attitude loop kept the vehicle spinning
        at its rate limit, and the velocity law burned wherever the spin pointed: 36 burns in
        orbit and 0 m/s left on `main`. With the loop fixed, the velocity law's throttle still
        overshot the main burn in one 1 s step and needed a second burn: 3 in all. Training
        runs at dt = 1, so the baseline must fly it.

        Delta-v left: 1603 m/s for the one-stack vehicle with its nose cones (#44). The bound was
        2000 m/s while the vehicle dropped 30 t of empty tanks and ended with 2702, 700 m/s of
        margin; 1200 leaves about 400. The bound guards against running dry, as at 0 m/s left
        above."""
        ship, burns = self._flight(dt=1.0)
        self.assertFalse(ship.crashed)
        r_target = KERBIN.radius_m + TARGET_ALT
        self.assertLessEqual(burns, 2, "correction burns after the periapsis cleared the atmosphere")
        self.assertLess(abs(ship.r_apoapsis - r_target), 500.0, "apoapsis off target [m]")
        self.assertLess(abs(ship.r_periapsis - r_target), 500.0, "periapsis off target [m]")
        self.assertGreater(ship.dv_remaining_mps(KERBIN), 1200.0)

    def test_mission_drops_nothing(self):
        """REGRESSION (#44): the mission dropped 30 t of empty tanks on the way up, which the
        craft, one stack with no decouplers, cannot do."""
        ship, _ = self._flight()
        self.assertFalse(ship.crashed)
        self.assertEqual(ship.staged_mass_kg, 0.0)

    def test_phases_only_advance(self):
        """Regression: an unlatched phase selector relit the engines on a finished orbit."""
        env = Environment(model=None, reinforcement_learning=False, dt=0.5,
                          max_steps=10, going_to_orbit=True, seed=0)
        order = {"ascent": 0, "coast": 1, "circularise": 2}
        seen = 0
        for _ in range(400):
            scripted_mission_action(env.ship, env.planet, env.target_alt_m, env.dt)
            rank = order[env.ship.mission_phase]
            self.assertGreaterEqual(rank, seen, "mission phase went backwards")
            seen = rank
            env.ship.make_force_iteration(dt=0.5, planet=env.planet)
            if env.ship.crashed:
                break


class TestScriptedBaseline(unittest.TestCase):
    def test_scripted_controller_reaches_orbit(self):
        """If this fails, the bug is in the simulator, not in the learning.

        4000 steps, `evaluate`'s episode length. The 1.10 start is the periapsis of a 434 x 75 km
        orbit. Since #38 it is flown by the apsis trims, which turn to retrograde too late for
        that periapsis and burn at the next one: on target at t = 2648 s for 229 m/s. The
        velocity law took 71 s and 250 m/s."""
        for vf in (0.80, 0.95, 1.10):
            env = run_scripted_episode(dt=1.0, max_steps=4000, velocity_factor=vf,
                                       record=False, verbose=False)
            ship = env.ship
            self.assertFalse(ship.crashed, f"v_factor={vf}")
            self.assertLess(ship.eccentricity, 0.02, f"v_factor={vf}")
            self.assertLess(
                abs(ship.semi_major_axis_m - (R_K + TARGET_ALT)) / (R_K + TARGET_ALT), 0.02, f"v_factor={vf}"
            )
            self.assertGreater(ship.r_periapsis, R_K + 0.9 * TARGET_ALT, f"v_factor={vf}")

    def test_lowers_an_orbit_for_the_hohmann_cost_without_entering_the_air(self):
        """REGRESSION (#38): from an 85 km circular orbit the velocity law handed over to the
        apsis trims only inside the 5 km band. Before that it took the periapsis down to 62.8 km,
        into the atmosphere, and spent 120 m/s in 22 burns. Lowering a circular orbit from 85 to
        75 km costs 16.8 m/s in two burns (Hohmann)."""
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=4000, seed=0)
        ship, planet = env.ship, env.planet
        alt = 85.0e3
        ship.position_m = np.array([R_K + alt, 0.0])
        ship.velocity_mps = np.array([0.0, planet.orbital_velocity_mps(altitude_m=alt)])
        ship.calculate_properties(planet=planet)
        ship.calculate_ra_rp(planet=planet)
        burns, was_on, min_rp, dv = 0, False, ship.r_periapsis, 0.0
        for _ in range(env.max_steps):
            throttle, rate = action_to_controls(scripted_action(ship, planet, env.target_alt_m, env.dt))
            burns += throttle > 0.0 and not was_on
            was_on = throttle > 0.0
            ship.throttle = throttle
            ship.command_pitch_rate(rate, env.dt)
            mass = ship.total_mass_kg
            ship.make_force_iteration(dt=env.dt, planet=planet)
            dv += ship.current_throttled_thrust_n / (0.5 * (mass + ship.total_mass_kg)) * env.dt
            min_rp = min(min_rp, ship.r_periapsis)
            self.assertFalse(ship.crashed)
        self.assertGreater(min_rp, R_K + planet.altitude_cutoff_m, "periapsis entered the atmosphere")
        self.assertLessEqual(burns, 4)
        self.assertLess(dv, 25.0, "delta-v spent [m/s]")
        r_target = R_K + TARGET_ALT
        self.assertLess(abs(ship.r_apoapsis - r_target), 5.0e3, "apoapsis off target [m]")
        self.assertLess(abs(ship.r_periapsis - r_target), 5.0e3, "periapsis off target [m]")

    def test_scripted_controller_is_on_target_from_the_evaluation_starts(self):
        """Gate 0a's bar is flyable: on `evaluate`'s own start distribution and first seeds, the
        scripted controller ends with both apsides within 5 km of the target (#36). If this
        fails, a learned policy cannot be asked to meet the gate either."""
        for seed in (424242, 424243, 424244):
            env = Environment(model=None, reinforcement_learning=True, dt=1.0, max_steps=4000,
                              progress_signal=HARDEST, sigma=0.0, seed=seed)
            ship, planet = env.ship, env.planet
            for _ in range(env.max_steps):
                throttle, rate = action_to_controls(scripted_action(ship, planet, env.target_alt_m, env.dt))
                ship.throttle = throttle
                ship.command_pitch_rate(rate, env.dt)
                ship.make_force_iteration(dt=env.dt, planet=planet)
                if ship.crashed:
                    break
            self.assertTrue(is_on_target(ship, planet, env.target_alt_m),
                            f"seed {seed}: ra/rp {(ship.r_apoapsis - R_K) / 1e3:.2f}/"
                            f"{(ship.r_periapsis - R_K) / 1e3:.2f} km")

    def test_scripted_controller_beats_doing_nothing(self):
        """The reward must actually prefer the good trajectory."""
        good = run_scripted_episode(dt=1.0, max_steps=600, velocity_factor=0.8,
                                    record=False, verbose=False)
        idle = run_scripted_episode(dt=1.0, max_steps=600, velocity_factor=0.8,
                                    record=False, verbose=False, throttle_override=0.0)
        self.assertGreater(good.episode_cumulated_rewards, 5.0 * idle.episode_cumulated_rewards)


class TestAttitudeLoop(unittest.TestCase):
    """The scripted attitude loop on its own: a 90 degree turn, engines off, so the reaction
    wheels are all the authority there is."""

    @staticmethod
    def _turn(ship, dt, turn_deg=90.0, seconds=60.0):
        ship.throttle = 0.0
        target = wrap_pi(ship.thrust_angle + math.radians(turn_deg))
        errors = []
        for _ in range(int(round(seconds / dt))):
            ship.command_pitch_rate(pitch_rate_towards(ship, target, dt), dt)
            errors.append(math.degrees(wrap_pi(ship.thrust_angle - target)))
        return np.array(errors)

    def test_turn_settles_without_overshoot(self):
        """REGRESSION (#22): the proportional loop (kp = 2/s) knew neither dt nor the vehicle's
        authority. The full stack, at 0.35 deg/s^2, passed the target by 33 deg at dt = 0.5 and
        35 deg at dt = 1 and was still swinging after 120 s. A braking-curve demand stops on it.
        """
        vehicles = {"full stack": dict(), "one tank": dict(n_boar=1, n_jumbo=1, n_x200=1)}
        for name, parts in vehicles.items():
            for dt in (0.5, 1.0):
                errors = self._turn(make_ship(**parts), dt)
                where = f"{name}, dt={dt}"
                self.assertLess(errors.max(), 1.0, f"passed the target by [deg], {where}")
                self.assertTrue((np.abs(errors[-int(round(20.0 / dt)):]) < 2.0).all(),
                                f"not settled within 2 deg over the last 20 s, {where}")

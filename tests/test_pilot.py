"""The scripted pilot (Gate 0p, #119): it flies the helmsman's orders through the vehicle's turn
rate and throttle. Each check below is also run on a broken pilot, to show that it fails there
(CLAUDE.md, Verification). Development starts only: hardest-start seeds from 1000, never Gate
0a's evaluation seeds 424242-424249."""

import math
import unittest

from ksp_sim.environment import Environment
from ksp_sim.helmsman import (BURN_DT_S, Burn, HelmsmanEpisode, burn_direction, decode, encode, fly,
                              scripted_order, true_anomaly)
from ksp_sim.mathutil import wrap_pi
from ksp_sim.pilot import IGNITION_CONE_RAD, ScriptedPilot
from tests.helpers import TARGET_ALT

HARDEST = 1.0e6
DEV_SEEDS = (1000, 1001, 1002, 1003)  # first order "now", from radially up: a 90 degree turn
DV_TOL_MPS = 0.01  # an order's delta-v, delivered


def episode(pilot, seed=1000, **start):
    start = start or {"progress_signal": HARDEST}
    env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=seed, **start)
    return HelmsmanEpisode.from_environment(env, pilot=pilot)


def traced(ep, angle_rad=None):
    """Record every integration step of `ep`, as the physics sees it: the attitude and rate the
    step flies with (after any command), the angular acceleration the command was limited by,
    the throttle, and `dv_spent_mps` before and after. With `angle_rad`, also the inertial
    attitude of that order's direction at the step's start. The first record is the start
    state, so a turn made before the first step is seen too."""
    ship, planet = ep.ship, ep.planet
    trace, step = [{"att": ship.attitude_rad, "rate": ship.pitch_rate_radps}], ep._step

    def recorded(dt):
        rec = {"t": ep.t, "dt": dt, "att": ship.attitude_rad, "rate": ship.pitch_rate_radps,
               "alpha": ship.max_pitch_accel_radps2, "throttle": ship.throttle, "dv0": ship.dv_spent_mps}
        if angle_rad is not None:
            d = burn_direction(ship, planet, angle_rad)
            rec["order_att"] = math.atan2(float(d[1]), float(d[0]))
        step(dt)
        rec["dv1"] = ship.dv_spent_mps
        trace.append(rec)

    ep._step = recorded
    return trace


def rate_violations(trace, ship) -> int:
    """Steps whose attitude moved faster than the rate cap, or whose rate changed faster than the
    vehicle's angular acceleration allows. A pilot that points at once fails the first."""
    bad = 0
    for prev, rec in zip(trace, trace[1:]):
        if abs(wrap_pi(rec["att"] - prev["att"])) > ship.max_pitch_rate_radps * rec["dt"] * (1 + 1e-9) + 1e-12:
            bad += 1
        elif abs(rec["rate"] - prev["rate"]) > rec["alpha"] * rec["dt"] * (1 + 1e-9) + 1e-12:
            bad += 1
    return bad


def now_order(ep, dv_mps, angle_rad=0.0):
    return encode(Burn(true_anomaly(ep.ship, ep.planet), dv_mps, angle_rad))


class Backwards(ScriptedPilot):
    """Broken: flies every order 180 degrees from its direction."""
    def fly(self, episode, nu, dv_mps, angle_rad):
        return super().fly(episode, nu, dv_mps, angle_rad + math.pi)


class NoTrim(ScriptedPilot):
    """Broken: full throttle to the end of the last step, as if the trim were missing."""
    @staticmethod
    def _throttle(remaining_mps, accel_mps2):
        return 100.0


class TestTurnRate(unittest.TestCase):
    def test_the_pilot_respects_the_turn_rate(self):
        for seed in DEV_SEEDS:
            pilot = ScriptedPilot()
            ep = episode(pilot, seed)
            trace = traced(ep)
            fly(ep, scripted_order)
            self.assertEqual(rate_violations(trace, ep.ship), 0, seed)
            self.assertGreater(len(pilot.flights), 1, seed)

    def test_the_exact_executor_fails_the_same_check(self):
        """The check can fail: the exact executor points at once."""
        ep = episode(None, DEV_SEEDS[0])
        trace = traced(ep)
        fly(ep, scripted_order)
        self.assertGreater(rate_violations(trace, ep.ship), 0)

    def test_a_turn_from_radially_up_takes_the_wheels_time(self):
        """The first order is "now", from radially up: about 90 degrees on the reaction wheels
        alone (engine off), which cannot be done faster than rest to rest at their acceleration."""
        for seed in DEV_SEEDS:
            pilot = ScriptedPilot()
            ep = episode(pilot, seed)
            alpha = ep.ship.reaction_wheel_torque_nm / ep.ship.moment_of_inertia_kgm2
            o = decode(scripted_order(ep))
            d = burn_direction(ep.ship, ep.planet, o.angle_rad)
            turn = abs(wrap_pi(math.atan2(float(d[1]), float(d[0])) - ep.ship.attitude_rad))
            self.assertGreater(turn, math.radians(80.0), seed)
            ep.step(scripted_order(ep))
            fastest = 2.0 * math.sqrt((turn - IGNITION_CONE_RAD - math.radians(3.0)) / alpha)
            self.assertGreater(pilot.flights[0].turn_s, fastest, seed)

    def test_later_orders_are_turned_for_during_the_coast(self):
        """A lead turn: an order after a coast ignites at its point, not a turn later."""
        later = 0
        for seed in DEV_SEEDS:
            pilot = ScriptedPilot()
            fly(episode(pilot, seed), scripted_order)
            for f in pilot.flights[1:]:
                self.assertGreater(f.t_arrive_s - f.t_order_s, 300.0, seed)  # it did coast
                self.assertLessEqual(f.turn_s, 1.0e-9, seed)
                later += 1
        self.assertGreater(later, 3)


class TestDeltaVCounts(unittest.TestCase):
    """`dv_spent_mps` is the thrust acceleration integrated over every step: a burn in the wrong
    direction counts in full (ROADMAP, Gate 0p)."""

    def fly_one(self, pilot, dv=100.0, angle=0.0):
        ep = episode(pilot, start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0)  # at apoapsis
        trace = traced(ep, angle)
        dv0 = ep.ship.dv_spent_mps
        ep.step(now_order(ep, dv, angle))
        burning = [r for r in trace[1:] if r["throttle"] > 0.0]
        order_att = burning[0]["order_att"]  # the order's direction where the burn starts
        useful = sum((r["dv1"] - r["dv0"]) * math.cos(wrap_pi(r["att"] - order_att)) for r in burning)
        worst = max(abs(wrap_pi(r["att"] - order_att)) for r in burning)
        return ep, ep.ship.dv_spent_mps - dv0, useful, worst

    def test_the_pilot_delivers_along_the_order(self):
        ep, spent, useful, worst = self.fly_one(ScriptedPilot())
        self.assertAlmostEqual(spent, 100.0, delta=DV_TOL_MPS)
        self.assertAlmostEqual(ep.burns[0][2], spent, places=9)
        self.assertLessEqual(worst, IGNITION_CONE_RAD + 1e-9)
        self.assertGreater(useful, 100.0 * math.cos(IGNITION_CONE_RAD) - DV_TOL_MPS)

    def test_a_backwards_burn_counts_in_full(self):
        ep, spent, useful, _ = self.fly_one(Backwards())
        self.assertAlmostEqual(spent, 100.0, delta=DV_TOL_MPS)  # spent in full ...
        self.assertAlmostEqual(ep.burns[0][2], spent, places=9)
        self.assertLess(useful, -99.0)  # ... and all of it the wrong way

    def test_burning_before_the_turn_counts_in_full(self):
        """Ignite at once, pointing up, and turn while burning: the whole burn is spent, much of
        it across the order."""
        ep, spent, useful, worst = self.fly_one(ScriptedPilot(cone_rad=math.pi))
        self.assertAlmostEqual(spent, 100.0, delta=DV_TOL_MPS)
        self.assertGreater(worst, math.radians(60.0))
        self.assertLess(useful, 90.0)


class TestDeltaVTolerance(unittest.TestCase):
    def test_every_order_delivers_its_delta_v(self):
        n = 0
        for seed in DEV_SEEDS:
            pilot = ScriptedPilot()
            fly(episode(pilot, seed), scripted_order)
            for f in pilot.flights:
                self.assertAlmostEqual(f.delivered_mps, f.ordered_mps, delta=DV_TOL_MPS, msg=seed)
                n += 1
        self.assertGreater(n, 6)

    def test_a_pilot_without_the_trim_misses_it(self):
        """The check can fail: without the last step's trim an order overshoots."""
        pilot = NoTrim()
        fly(episode(pilot, DEV_SEEDS[0]), scripted_order)
        self.assertGreater(max(abs(f.delivered_mps - f.ordered_mps) for f in pilot.flights), DV_TOL_MPS)


class TestAgainstTheExactExecutor(unittest.TestCase):
    def test_pointed_at_the_first_order_it_flies_as_the_exact_executor(self):
        """With no turn to make at the start, every later turn is made during a coast, and the
        pilot's episode is the exact executor's to within 1e-3 m/s: what the pilot costs on the
        hardest starts is the first turn (#119)."""
        for seed in DEV_SEEDS:
            exact = fly(episode(None, seed), scripted_order)
            ep = episode(ScriptedPilot(), seed)
            d = burn_direction(ep.ship, ep.planet, decode(scripted_order(ep)).angle_rad)
            ep.ship.attitude_rad = math.atan2(float(d[1]), float(d[0]))
            fly(ep, scripted_order)
            self.assertEqual((ep.outcome, ep.decisions), (exact.outcome, exact.decisions), seed)
            self.assertAlmostEqual(ep.ship.dv_spent_mps, exact.ship.dv_spent_mps, delta=1e-3, msg=seed)

    def test_a_kepler_coast_is_refused(self):
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=1000,
                          progress_signal=HARDEST)
        with self.assertRaises(ValueError):
            HelmsmanEpisode.from_environment(env, coast="kepler", pilot=ScriptedPilot())

    def test_without_a_pilot_the_exact_executor_flies(self):
        self.assertIsNone(episode(None).pilot)
        env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=1000)
        self.assertIsNone(HelmsmanEpisode.from_environment(env).pilot)


if __name__ == "__main__":
    unittest.main()

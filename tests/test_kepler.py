"""The exact two-body coast (simulator speed, part 2): the propagator against a fine numerical
integration, its anomaly and atmosphere-edge helpers, and the episode's opt-in `coast="kepler"`."""

import math
import os
import tempfile
import unittest

import numpy as np
import pytest

from ksp_sim import kepler
from ksp_sim.helmsman import COASTS, HelmsmanEpisode, eccentricity_vector, fly, scripted_order, true_anomaly
from ksp_sim.rl.train_helmsman import HelmsmanConfig, new_episode
from tests.helpers import KERBIN, MU, R_K


def orbit_state(rp_alt_m, ra_alt_m, nu=0.0, retrograde=False):
    """Position and velocity at true anomaly `nu` on the orbit with the given apsis altitudes."""
    rp, ra = R_K + rp_alt_m, R_K + ra_alt_m
    a, e = (rp + ra) / 2.0, (ra - rp) / (ra + rp)
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * math.cos(nu))
    pos = r * np.array([math.cos(nu), math.sin(nu)])
    vel = math.sqrt(MU / p) * np.array([-math.sin(nu), e + math.cos(nu)])
    if retrograde:
        pos, vel = pos * np.array([1.0, -1.0]), vel * np.array([-1.0, 1.0])
    return pos, vel


def fine_verlet(r, v, dt_total, h=0.02):
    r, v = np.array(r, float), np.array(v, float)
    n = int(round(dt_total / h))
    acc = lambda x: -MU * x / (x @ x) ** 1.5
    a = acc(r)
    for _ in range(n):
        v = v + 0.5 * h * a
        r = r + h * v
        a = acc(r)
        v = v + 0.5 * h * a
    return r, v


class TestPropagate(unittest.TestCase):
    CASES = [(75e3, 75e3, 0.0, False), (80e3, 250e3, 1.0, False), (71e3, 120e3, 4.0, True),
             (500e3, 9000e3, 2.5, False)]

    def test_one_period_returns_to_the_start(self):
        for rp, ra, nu, retro in self.CASES:
            r0, v0 = orbit_state(rp, ra, nu, retro)
            a = kepler.semi_major_axis_m(r0, v0, MU)
            r1, v1 = kepler.propagate(r0, v0, MU, 2.0 * math.pi * math.sqrt(a ** 3 / MU))
            np.testing.assert_allclose(r1, r0, atol=1e-4)
            np.testing.assert_allclose(v1, v0, atol=1e-7)

    def test_energy_and_angular_momentum_are_kept(self):
        for rp, ra, nu, retro in self.CASES:
            r0, v0 = orbit_state(rp, ra, nu, retro)
            for dt in (1.0, 333.3, 4000.0, 123456.7):
                r1, v1 = kepler.propagate(r0, v0, MU, dt)
                energy = lambda r, v: v @ v / 2.0 - MU / math.sqrt(r @ r)
                self.assertAlmostEqual(energy(r1, v1) / energy(r0, v0), 1.0, places=11)
                h = lambda r, v: r[0] * v[1] - r[1] * v[0]
                self.assertAlmostEqual(h(r1, v1) / h(r0, v0), 1.0, places=11)

    def test_matches_a_fine_integration(self):
        for rp, ra, nu, retro in self.CASES[:3]:
            r0, v0 = orbit_state(rp, ra, nu, retro)
            r1, v1 = kepler.propagate(r0, v0, MU, 1500.0)
            rf, vf = fine_verlet(r0, v0, 1500.0)
            self.assertLess(np.linalg.norm(r1 - rf), 1.0)      # metres, after 1500 s
            self.assertLess(np.linalg.norm(v1 - vf), 1e-3)

    def test_refuses_an_unbound_trajectory(self):
        r0 = np.array([R_K + 75e3, 0.0])
        with self.assertRaises(ValueError):
            kepler.propagate(r0, np.array([0.0, 1.5 * math.sqrt(2 * MU / (R_K + 75e3))]), MU, 10.0)


class TestAnomalyHelpers(unittest.TestCase):
    def test_time_between_lands_on_the_target_anomaly(self):
        r0, v0 = orbit_state(80e3, 250e3, 0.7)
        e = 170e3 / (2 * R_K + 330e3)
        a = R_K + 165e3
        for target in (0.0, 1.0, math.pi, 5.5):
            r1, v1 = kepler.propagate(r0, v0, MU, kepler.time_between(0.7, target, e, a, MU))
            nu1 = math.atan2(r1[1], r1[0]) % (2 * math.pi)  # periapsis on +x in orbit_state
            self.assertAlmostEqual(math.cos(nu1 - target), 1.0, places=12)

    def test_entry_anomaly_is_on_the_edge_and_descending(self):
        r_edge = R_K + 70e3
        r0, v0 = orbit_state(40e3, 120e3, 2.0)
        e = 80e3 / (2 * R_K + 160e3)
        a = R_K + 80e3
        nu_e = kepler.entry_true_anomaly(r_edge, e, a)
        self.assertTrue(math.pi < nu_e < 2 * math.pi)
        r1, v1 = kepler.propagate(r0, v0, MU, kepler.time_between(2.0, nu_e, e, a, MU))
        self.assertAlmostEqual(math.sqrt(r1 @ r1), r_edge, delta=1e-4)
        self.assertLess(r1 @ v1, 0.0)
        self.assertTrue(math.isnan(kepler.entry_true_anomaly(r_edge, 0.01, R_K + 200e3)))


class TestKeplerCoast(unittest.TestCase):
    def test_default_and_choices(self):
        self.assertEqual(COASTS, ("verlet", "kepler"))
        self.assertEqual(HelmsmanConfig().coast, "verlet")
        self.assertEqual(new_episode("grazing", 0).coast, "verlet")
        self.assertEqual(new_episode("grazing", 0, coast="kepler").coast, "kepler")
        with self.assertRaises(ValueError):
            new_episode("grazing", 0, coast="rk4")

    def test_coast_to_arrives_exactly(self):
        ep = new_episode("hardest", 424243, coast="kepler")
        ep.ship.position_m, ep.ship.velocity_mps = orbit_state(90e3, 200e3, 0.3)
        ep.ship.calculate_properties(planet=ep.planet)
        ep.ship.calculate_ra_rp(planet=ep.planet)
        ep.coast_to(2.0)
        self.assertAlmostEqual(true_anomaly(ep.ship, ep.planet), 2.0, places=8)

    def test_hands_over_to_verlet_in_the_atmosphere(self):
        ep = new_episode("hardest", 424243, coast="kepler")
        ep.ship.position_m, ep.ship.velocity_mps = orbit_state(50e3, 150e3, 2.5)  # high, outbound
        ep.ship.calculate_properties(planet=ep.planet)
        ep.ship.calculate_ra_rp(planet=ep.planet)
        self.assertEqual(ep._kepler_leg(ep.episode_s), "entered")
        self.assertAlmostEqual(ep.ship.current_alt_m, 70e3, delta=1e-3)
        self.assertIsNone(ep._kepler_leg(ep.episode_s))  # in the air (on the edge): Verlet steps

    def _place(self, ep, rp_alt_m, ra_alt_m, nu):
        ep.ship.position_m, ep.ship.velocity_mps = orbit_state(rp_alt_m, ra_alt_m, nu)
        ep.ship.calculate_properties(planet=ep.planet)
        ep.ship.calculate_ra_rp(planet=ep.planet)
        return ep

    def _record_legs(self, ep):
        """Wrap the episode's leg and step methods to log what `coast_until` does."""
        log, leg, step = [], ep._kepler_leg, ep._step

        def logged_leg(*a, **k):
            what = leg(*a, **k)
            log.append((what, ep.t, ep.ship.current_alt_m))
            return what

        def logged_step(dt):
            step(dt)
            log.append(("verlet", ep.t, ep.ship.current_alt_m))
        ep._kepler_leg, ep._step = logged_leg, logged_step
        return log

    def test_coast_until_ends_exactly_at_t_end(self):
        """Wholly above the air, one time leg lands on `t_end` and on the exact orbit there."""
        ep = self._place(new_episode("hardest", 424243, coast="kepler"), 90e3, 200e3, 0.3)
        r0, v0 = ep.ship.position_m - ep.planet.position_m, ep.ship.velocity_mps - ep.planet.velocity_mps
        log = self._record_legs(ep)
        ep.coast_until(1234.5)
        self.assertEqual(ep.t, 1234.5)
        self.assertEqual([what for what, _, _ in log], ["time"])
        r1, v1 = kepler.propagate(r0, v0, MU, 1234.5)
        np.testing.assert_allclose(ep.ship.position_m - ep.planet.position_m, r1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(ep.ship.velocity_mps - ep.planet.velocity_mps, v1, rtol=0, atol=1e-9)
        verlet = self._place(new_episode("hardest", 424243), 90e3, 200e3, 0.3)
        verlet.coast_until(1234.5)
        self.assertEqual(verlet.t, 1234.5)
        self.assertLess(np.linalg.norm(verlet.ship.position_m - ep.ship.position_m), 100.0)

    def test_coast_until_enters_the_air_and_goes_on_with_verlet(self):
        """An orbit dipping to 60 km: a leg to the edge, Verlet steps through the air with drag,
        and back on the exact orbit once out of it."""
        ep = self._place(new_episode("hardest", 424243, coast="kepler"), 60e3, 150e3, 2.5)
        log = self._record_legs(ep)
        ep.coast_until(4000.0)
        kinds = [what for what, _, _ in log]
        first = kinds.index("entered")
        self.assertEqual(kinds[first + 1], None)  # on the edge: no leg applies
        self.assertEqual(kinds[first + 2], "verlet")
        self.assertAlmostEqual(log[first][2], 70e3, delta=1e-3)
        lows = [alt for what, _, alt in log[first + 1:] if what == "verlet"]
        self.assertLess(min(lows), 70e3)  # it flew through the air on Verlet steps
        back = [(what, alt) for what, _, alt in log[first + 2:] if what in ("entered", "time")]
        self.assertTrue(back, "never back on the exact orbit after the air")
        self.assertGreaterEqual(back[0][1], 70e3 - 1e-3)  # each later leg starts above the air
        self.assertEqual(ep.t, 4000.0)
        self.assertFalse(ep.ship.crashed)
        verlet = self._place(new_episode("hardest", 424243), 60e3, 150e3, 2.5)
        verlet.coast_until(4000.0)
        self.assertLess(abs(verlet.ship.r_apoapsis - ep.ship.r_apoapsis), 2.0e3)

    def test_scripted_helmsman_still_flies_gate_0a(self):
        for seed in range(424242, 424250):
            for enc, cap in (("linear", 5), ("squared", 10)):
                ep = fly(new_episode("hardest", seed, dv_encoding=enc, decisions_max=cap, coast="kepler"),
                         scripted_order)
                self.assertEqual(ep.outcome, "on_target", (seed, enc))


@pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
class TestEvaluateWithAnotherCoast(unittest.TestCase):
    def test_evaluate_only_with_kepler_keeps_the_runs_own_evaluation(self):
        import json
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "2", "--seed", "1"])
            own = os.path.join(run_dir, "eval-helmsman.json")
            before = open(own, "rb").read()
            self.assertEqual(json.loads(before)["hardest"]["coast"], "verlet")
            th.main(["--run-dir", run_dir, "--evaluate-only", "--coast", "kepler"])
            self.assertEqual(open(own, "rb").read(), before)
            other = json.load(open(os.path.join(run_dir, "eval-helmsman-coast-kepler.json")))
            self.assertEqual((other["hardest"]["coast"], other["fixed_grazing"]["coast"]), ("kepler", "kepler"))
            self.assertEqual(other["hardest"]["episodes"], 8)
            self.assertEqual(json.load(open(os.path.join(run_dir, "config.json")))["coast"], "verlet")

    def test_a_kepler_run_is_cross_checked_with_verlet(self):
        import json
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "2", "--seed", "1",
                     "--coast", "kepler"])
            own = json.load(open(os.path.join(run_dir, "eval-helmsman.json")))
            other = json.load(open(os.path.join(run_dir, "eval-helmsman-coast-verlet.json")))
            self.assertEqual((own["hardest"]["coast"], other["hardest"]["coast"]), ("kepler", "verlet"))
            cc = own["cross_check"]
            self.assertEqual(cc["other_coast"], "verlet")
            self.assertEqual(cc["episodes_compared"], 9)
            for coast, r in (("kepler", own), ("verlet", other)):
                for name in th.EVAL_SECTIONS:
                    self.assertEqual(cc["counts"][coast][name]["on_target"], r[name]["on_target_orbits"])
                    self.assertEqual(cc["counts"][coast][name]["stable"], r[name]["stable_orbits"])
            self.assertEqual(cc, th.compare_coasts({k: own[k] for k in th.EVAL_SECTIONS}, other))
            self.assertNotIn("cross_check", other)

    def test_a_verlet_run_is_not_cross_checked(self):
        import json
        from ksp_sim.rl import train_helmsman as th
        with tempfile.TemporaryDirectory() as run_dir:
            th.main(["--run-dir", run_dir, "--epochs", "1", "--episodes-per-epoch", "2", "--seed", "1"])
            self.assertNotIn("cross_check", json.load(open(os.path.join(run_dir, "eval-helmsman.json"))))
            self.assertFalse(os.path.exists(os.path.join(run_dir, "eval-helmsman-coast-verlet.json")))


class TestCompareCoasts(unittest.TestCase):
    """The cross-check's comparison on two hand-made evaluations."""

    @staticmethod
    def result(coast, outcomes, apsides):
        sections = {}
        for name, outs, aps in (("fixed_grazing", outcomes[:1], apsides[:1]), ("hardest", outcomes[1:], apsides[1:])):
            eps = [{"outcome": o, "apoapsis_km": a, "periapsis_km": p} for o, (a, p) in zip(outs, aps)]
            sections[name] = {"episodes": len(eps), "coast": coast,
                              "on_target_orbits": sum(o == "on_target" for o in outs),
                              "stable_orbits": sum(o in ("on_target", "stable") for o in outs),
                              "per_episode": eps}
        return sections

    def test_disagreements_and_gaps(self):
        from ksp_sim.rl.train_helmsman import compare_coasts
        a = self.result("kepler", ["on_target", "on_target", "stable", "crashed", "decaying"],
                        [(75.0, 74.0), (76.0, 73.0), (90.0, 72.0), (None, None), (71.0, 66.0)])
        b = self.result("verlet", ["on_target", "stable", "stable", "crashed", "on_target"],
                        [(75.1, 74.0), (81.2, 73.0), (90.0, 71.5), (None, None), (72.0, 70.5)])
        cc = compare_coasts(a, b)
        self.assertEqual(cc["other_coast"], "verlet")
        self.assertEqual(cc["outcomes_differ"], [["hardest", 0, "on_target", "stable"],
                                                 ["hardest", 3, "decaying", "on_target"]])
        self.assertEqual(cc["episodes_compared"], 5)
        self.assertEqual(cc["counts"]["kepler"]["hardest"], {"on_target": 1, "stable": 2, "episodes": 4})
        self.assertEqual(cc["counts"]["verlet"]["hardest"], {"on_target": 1, "stable": 3, "episodes": 4})
        self.assertEqual((cc["max_abs_d_apoapsis_km"], cc["max_abs_d_periapsis_km"]), (5.2, 4.5))

    def test_agreement(self):
        from ksp_sim.rl.train_helmsman import compare_coasts
        a = self.result("kepler", ["on_target", "crashed"], [(75.0, 74.0), (None, None)])
        b = self.result("verlet", ["on_target", "crashed"], [(75.0, 74.0), (None, None)])
        cc = compare_coasts(a, b)
        self.assertEqual((cc["outcomes_differ"], cc["max_abs_d_apoapsis_km"]), ([], 0.0))


if __name__ == "__main__":
    unittest.main()

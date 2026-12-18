"""The learned pilot's frame (Gate 0p, step two; #123): its loop, its score and its trainer. Each
check is also run on a broken case where one exists (CLAUDE.md, Verification). Development seeds
only: never Gate 0a's evaluation seeds 424242-424249."""

import math
import tempfile
import unittest

import numpy as np
import pytest

from ksp_sim.environment import Environment
from ksp_sim.helmsman import HelmsmanEpisode, fly, scripted_order
from ksp_sim.pilot import (CORRECTION_CAP, DV_FLOOR_MPS, ORDER_ENCODINGS, PILOT_OBS_DIM, THROTTLE_MAPS, LearnedPilot,
                           _rate_demand, correction_dv_mps, observe_order, order_score, order_size_obs,
                           throttle_fraction)
from ksp_sim.rl.train_pilot import PILOT_SEED_BASE, PilotConfig, episode_seed
from tests.test_pilot import rate_violations, traced

MU = 3.5316e12
R = 600.0e3


def episode(pilot, seed=1001):
    env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=seed, progress_signal=1.0e6)
    return HelmsmanEpisode.from_environment(env, pilot=pilot)


def cone_policy(box, cone_deg=30.0, offset_deg=0.0, burn=True):
    """Turn at the wheels' braking curve; full throttle within `cone_deg` of the order."""
    def policy(obs):
        ship = box["ep"].ship
        err = math.atan2(obs[0], obs[1]) + math.radians(offset_deg)
        rate = _rate_demand(ship, ship.attitude_rad + err, 0.1)
        return np.array([(rate + 1.0) / 2.0, 1.0 if burn and abs(err) <= math.radians(cone_deg) else 0.0])
    return policy


def first_order(seed=1001, **kw):
    box = {}
    pilot = LearnedPilot(cone_policy(box, **kw), score=True)
    ep = episode(pilot, seed)
    box["ep"] = ep
    ep.step(scripted_order(ep))
    return ep, pilot.orders[0][1]


class TestCorrection(unittest.TestCase):
    def test_the_same_orbit_needs_nothing(self):
        self.assertEqual(correction_dv_mps(MU, R + 70e3, R + 90e3, R + 70e3, R + 90e3), 0.0)

    def test_one_apsis_is_one_burn(self):
        """From 70 x 75 km to 75 x 75 km: one burn at the 75 km apsis, by vis-viva."""
        v = lambda r, rp, ra: math.sqrt(MU * (2.0 / r - 2.0 / (rp + ra)))
        expected = v(R + 75e3, R + 75e3, R + 75e3) - v(R + 75e3, R + 70e3, R + 75e3)
        self.assertAlmostEqual(correction_dv_mps(MU, R + 70e3, R + 75e3, R + 75e3, R + 75e3), expected, places=9)

    def test_each_apsis_counts(self):
        """A broken correction that read one apsis would miss the other."""
        self.assertGreater(correction_dv_mps(MU, R + 70e3, R + 90e3, R + 75e3, R + 90e3), 1.0)
        self.assertGreater(correction_dv_mps(MU, R + 70e3, R + 90e3, R + 70e3, R + 80e3), 1.0)

    def test_a_nearer_miss_needs_less(self):
        c = [correction_dv_mps(MU, R + 75e3 - d, R + 75e3, R + 75e3, R + 75e3) for d in (1e3, 5e3, 20e3)]
        self.assertLess(c[0], c[1])
        self.assertLess(c[1], c[2])


class TestScore(unittest.TestCase):
    def test_exact_is_zero_and_the_cap_holds(self):
        self.assertEqual(order_score(0.0, 300.0), 0.0)
        self.assertEqual(order_score(1e6, 300.0), -CORRECTION_CAP)
        self.assertAlmostEqual(order_score(30.0, 300.0), -0.1)
        self.assertAlmostEqual(order_score(1.0, 2.0), -1.0 / DV_FLOOR_MPS)  # small orders: the floor

    def test_the_hardest_order_ranks_the_pilots(self):
        """A first order "now" from radially up (446 m/s, seed 1001): the 30 degree script beats
        turn-first, which beats igniting at once; a burn the wrong way is a clear failure. A broken
        score that compared the Δv delivered, not the orbits, would give every one of them 0."""
        scores = {name: first_order(**kw)[1].score for name, kw in (
            ("30", dict(cone_deg=30.0)), ("1", dict(cone_deg=1.0)), ("at once", dict(cone_deg=180.0)),
            ("wrong way", dict(cone_deg=30.0, offset_deg=180.0)))}
        self.assertLess(scores["30"], 0.0)
        self.assertGreater(scores["30"], scores["1"])
        self.assertGreater(scores["1"], scores["at once"])
        self.assertLess(scores["wrong way"], -1.5)

    def test_a_pilot_that_never_burns_scores_the_whole_order(self):
        ep, f = first_order(burn=False)
        self.assertEqual(f.delivered_mps, 0.0)
        self.assertAlmostEqual(f.score, -1.0, delta=0.01)
        self.assertAlmostEqual(f.t_ignite_s - f.t_arrive_s, 120.0, delta=0.6)  # ended by ORDER_S_MAX


class TestTheLoop(unittest.TestCase):
    def test_random_decisions_respect_the_turn_rate(self):
        rng = np.random.default_rng(3)
        pilot = LearnedPilot(lambda obs: rng.uniform(0.0, 1.0, 2))
        ep = episode(pilot, 1002)
        trace = traced(ep)
        fly(ep, scripted_order)
        self.assertEqual(rate_violations(trace, ep.ship), 0)
        self.assertGreater(len(pilot.orders), 0)

    def test_the_burn_ends_at_the_ordered_delta_v(self):
        ep, f = first_order()
        self.assertAlmostEqual(f.delivered_mps, f.ordered_mps, delta=0.01)

    def test_a_backwards_burn_counts_in_full(self):
        ep, f = first_order(offset_deg=180.0)
        self.assertAlmostEqual(f.delivered_mps, f.ordered_mps, delta=0.01)
        self.assertAlmostEqual(ep.burns[0][2], f.delivered_mps, places=9)

    def test_the_observation(self):
        box = {}
        seen = []
        policy = cone_policy(box)
        pilot = LearnedPilot(lambda obs: (seen.append(obs), policy(obs))[1])
        ep = episode(pilot)
        box["ep"] = ep
        ep.step(scripted_order(ep))
        self.assertEqual(seen[0].shape, (PILOT_OBS_DIM,))
        self.assertAlmostEqual(math.degrees(math.atan2(seen[0][0], seen[0][1])), 90.0, delta=1.0)  # radially up
        self.assertAlmostEqual(seen[0][3], 1.0)   # nothing delivered yet
        self.assertLess(seen[-1][3], 0.01)        # nearly all delivered at the last decision

    def test_the_order_hook_changes_both_sides(self):
        box = {}
        pilot = LearnedPilot(cone_policy(box), score=True, order_hook=lambda e, dv, a: (dv / 2.0, a))
        ep = episode(pilot)
        box["ep"] = ep
        ordered = None
        from ksp_sim.helmsman import decode
        ordered = decode(scripted_order(ep)).dv_mps
        ep.step(scripted_order(ep))
        f = pilot.orders[0][1]
        self.assertAlmostEqual(f.ordered_mps, ordered / 2.0, places=9)
        self.assertAlmostEqual(f.delivered_mps, ordered / 2.0, delta=0.01)
        self.assertGreater(f.score, -0.2)  # compared with the exact executor flying the same half order


class TestThrottleMap(unittest.TestCase):
    """#125: "off-half" makes the lower half of u1 engine off; "linear" stays link 21's."""

    def test_linear_is_u1(self):
        for u in (0.0, 0.04, 0.3, 0.5, 1.0):
            self.assertEqual(throttle_fraction(u, "linear"), u)
        self.assertEqual(throttle_fraction(-0.2), 0.0)
        self.assertEqual(throttle_fraction(1.3), 1.0)

    def test_off_half(self):
        for u, t in ((0.0, 0.0), (0.3, 0.0), (0.5, 0.0), (0.6, 0.2), (0.75, 0.5), (1.0, 1.0), (1.4, 1.0), (-1.0, 0.0)):
            self.assertAlmostEqual(throttle_fraction(u, "off-half"), t, places=12)

    def test_an_unknown_mapping_is_refused(self):
        with self.assertRaises(ValueError):
            throttle_fraction(0.5, "square")
        with self.assertRaises(ValueError):
            LearnedPilot(lambda obs: (0.5, 0.5), throttle_map="square")
        with self.assertRaises(ValueError):
            PilotConfig(scripted_share=1.0, throttle_map="square")
        self.assertEqual(THROTTLE_MAPS, ("linear", "off-half"))

    def test_a_mean_action_below_half_holds_the_engine_off(self):
        """u1 = 0.45 burns under "linear" (45 %) and burns nothing under "off-half": the order runs
        to its time limit undelivered, and the pilot only turns."""
        delivered = {}
        for mapping in THROTTLE_MAPS:
            pilot = LearnedPilot(lambda obs: np.array([0.5, 0.45]), score=True, throttle_map=mapping)
            ep = episode(pilot)
            ep.step(scripted_order(ep))
            delivered[mapping] = pilot.orders[0][1].delivered_mps
        self.assertGreater(delivered["linear"], 1.0)
        self.assertEqual(delivered["off-half"], 0.0)

    def test_the_default_is_linear(self):
        self.assertEqual(LearnedPilot(lambda obs: (0.5, 0.5)).throttle_map, "linear")
        self.assertEqual(PilotConfig(scripted_share=1.0).throttle_map, "linear")


class TestOrderEncoding(unittest.TestCase):
    """#127: "log" puts the order's size on the helmsman's log scale; "linear" stays order / 1000."""

    def test_linear_is_order_over_1000(self):
        for dv in (0.0, 35.5, 405.5, 1000.0, 1250.0):
            self.assertEqual(order_size_obs(dv, "linear"), dv / 1000.0)
        self.assertEqual(order_size_obs(35.5), 0.0355)

    def test_log_is_the_helmsmans_scale(self):
        from ksp_sim.helmsman import _x_log
        for dv in (0.0, 1.0, 10.0, 35.5, 405.5, 1000.0, 1250.0):
            self.assertAlmostEqual(order_size_obs(dv, "log"), _x_log(dv), places=12)
        self.assertEqual(order_size_obs(0.0, "log"), 0.0)
        self.assertAlmostEqual(order_size_obs(1000.0, "log"), 1.0, places=12)
        self.assertAlmostEqual(order_size_obs(35.5, "log"), math.log(36.5) / math.log(1001.0), places=12)
        self.assertEqual(order_size_obs(-3.0, "log"), 0.0)

    def test_it_replaces_one_entry_and_nothing_else(self):
        """The two encodings' observations differ in the order-size entry (index 4) alone."""
        pilot = LearnedPilot(lambda obs: (0.5, 0.5))
        ep = episode(pilot)
        ep.ship.calculate_properties(planet=ep.planet)
        a = observe_order(ep.ship, ep.planet, 0.3, 35.5, 2.0, 4.0)
        b = observe_order(ep.ship, ep.planet, 0.3, 35.5, 2.0, 4.0, "log")
        self.assertEqual(a.shape, (PILOT_OBS_DIM,))
        self.assertEqual(b.shape, (PILOT_OBS_DIM,))
        np.testing.assert_array_equal(np.delete(a, 4), np.delete(b, 4))
        self.assertEqual(a[4], 0.0355)
        self.assertAlmostEqual(b[4], order_size_obs(35.5, "log"), places=12)

    def test_the_pilot_observes_with_its_encoding(self):
        for encoding in ORDER_ENCODINGS:
            seen = []

            def policy(obs):
                seen.append(float(obs[4]))
                return np.array([0.5, 0.45])
            pilot = LearnedPilot(policy, throttle_map="off-half", order_encoding=encoding)
            ep = episode(pilot)
            ep.step(scripted_order(ep))
            self.assertTrue(seen)
            ordered = pilot.orders[0][1].ordered_mps
            self.assertGreater(ordered, 1.0)
            self.assertAlmostEqual(seen[0], order_size_obs(ordered, encoding), places=12)

    def test_an_unknown_encoding_is_refused(self):
        with self.assertRaises(ValueError):
            order_size_obs(35.5, "sqrt")
        with self.assertRaises(ValueError):
            LearnedPilot(lambda obs: (0.5, 0.5), order_encoding="sqrt")
        with self.assertRaises(ValueError):
            PilotConfig(scripted_share=1.0, order_encoding="sqrt")
        self.assertEqual(ORDER_ENCODINGS, ("linear", "log"))

    def test_the_default_is_linear(self):
        self.assertEqual(LearnedPilot(lambda obs: (0.5, 0.5)).order_encoding, "linear")
        self.assertEqual(PilotConfig(scripted_share=1.0).order_encoding, "linear")


class TestTrainingSeeds(unittest.TestCase):
    def test_disjoint_from_every_other_set(self):
        for seed in (1, 9):
            for epoch in (0, 999):
                for k in (0, 999):
                    s = episode_seed(PilotConfig(seed=seed, scripted_share=1.0), epoch, k)
                    self.assertGreaterEqual(s, PILOT_SEED_BASE)
                    self.assertFalse(424242 <= s <= 424249 or s < 1.1e6 or 2.0e6 <= s < 2.2e6 or s >= 1e8)

    def test_learned_helmsmen_are_needed_unless_all_orders_are_scripted(self):
        with self.assertRaises(ValueError):
            PilotConfig(scripted_share=0.5)
        PilotConfig(scripted_share=1.0)


@pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
class TestTrainer(unittest.TestCase):
    def test_the_numpy_policy_is_the_model(self):
        from ksp_sim.rl import model as rl_model
        from ksp_sim.rl.train_pilot import numpy_policy
        model = rl_model.build_model(obs_dim=PILOT_OBS_DIM, hidden=16, layers=2, action_dim=2)
        obs = np.random.default_rng(0).uniform(-1, 1, (5, PILOT_OBS_DIM)).astype(np.float32)
        mu, value = model(obs)
        f = numpy_policy(model.get_weights())
        for i in range(5):
            m, v = f(obs[i])
            np.testing.assert_allclose(m, np.asarray(mu)[i], atol=1e-5)
            self.assertAlmostEqual(v, float(np.asarray(value)[i, 0]), places=4)

    def test_two_epochs_run(self):
        import csv
        import os
        from ksp_sim.rl.train_pilot import train
        with tempfile.TemporaryDirectory() as d:
            row = train(PilotConfig(scripted_share=1.0, epochs=2, episodes_per_epoch=2, hidden=16), d,
                        log=lambda *a: None)
            rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
            self.assertEqual(len(rows), 2)
            self.assertGreater(row["orders"], 0)
            self.assertLessEqual(row["mean_score"], 0.0)

    def test_the_mapping_travels_from_the_command_line_to_the_gate_tool(self):
        """`--throttle-map off-half` is written to config.json, and the gate tool's loader flies
        the run with it; a config.json without the key (runs before #125) loads as "linear"."""
        import json
        import os
        import sys
        from ksp_sim.rl.train_pilot import main
        sys.path.insert(0, "tools")
        try:
            import pilot_gate0p
        finally:
            sys.path.remove("tools")
        with tempfile.TemporaryDirectory() as d:
            main(["--run-dir", d, "--scripted-share", "1.0", "--epochs", "1", "--episodes-per-epoch", "1",
                  "--hidden", "16", "--throttle-map", "off-half", "--no-eval"])
            cfg = json.load(open(os.path.join(d, "config.json")))
            self.assertEqual(cfg["throttle_map"], "off-half")
            self.assertEqual(pilot_gate0p.learned(d)().throttle_map, "off-half")
            del cfg["throttle_map"]
            json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
            self.assertEqual(pilot_gate0p.learned(d)().throttle_map, "linear")

    def test_the_order_encoding_travels_from_the_command_line_to_the_gate_tool(self):
        """`--order-encoding log` is written to config.json, and the gate tool's loader flies the
        run with it; a config.json without the key (runs before #127) loads as "linear"."""
        import json
        import os
        import sys
        from ksp_sim.rl.train_pilot import main
        sys.path.insert(0, "tools")
        try:
            import pilot_gate0p
        finally:
            sys.path.remove("tools")
        with tempfile.TemporaryDirectory() as d:
            main(["--run-dir", d, "--scripted-share", "1.0", "--epochs", "1", "--episodes-per-epoch", "1",
                  "--hidden", "16", "--throttle-map", "off-half", "--order-encoding", "log", "--no-eval"])
            cfg = json.load(open(os.path.join(d, "config.json")))
            self.assertEqual(cfg["order_encoding"], "log")
            pilot = pilot_gate0p.learned(d)()
            self.assertEqual((pilot.order_encoding, pilot.throttle_map), ("log", "off-half"))
            del cfg["order_encoding"]
            json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
            self.assertEqual(pilot_gate0p.learned(d)().order_encoding, "linear")
        with self.assertRaises(SystemExit):
            main(["--run-dir", "unused", "--order-encoding", "sqrt"])


if __name__ == "__main__":
    unittest.main()

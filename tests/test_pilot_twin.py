"""Twin trajectories (#129; ksp_sim/pilot_twin.py): the two branches are the same episode up to
decision k, the scripted branch reproduces the plain run, and the score prices outcomes."""
import copy
import math
import unittest

import numpy as np
import pytest

from ksp_sim import pilot_twin
from ksp_sim.helmsman import DV_MAX_MPS, fly, scripted_order
from ksp_sim.pilot import LearnedPilot, ScriptedPilot
from ksp_sim.rl.train_helmsman import new_episode

SEED = 424242  # the gate's hardest: the scripted pilot flies four orders


def _bits(x):
    return np.asarray(x, dtype=float).tobytes()


def state(ep):
    """Everything that moves, bit for bit."""
    s = ep.ship
    return (ep.t.hex(), _bits(s.position_m), _bits(s.velocity_mps), float(s.attitude_rad).hex(),
            float(s.pitch_rate_radps).hex(), float(s.dv_spent_mps).hex(), float(s.total_mass_kg).hex(),
            float(s.throttle).hex(), s.crashed, ep.decisions, ep.done, ep.ended_by,
            [tuple(float(v).hex() for v in b) for b in ep.burns])


def plain(seed=SEED, attitude=None):
    ep = new_episode("hardest", seed)
    if attitude is not None:
        ep.ship.attitude_rad = attitude
    copies, flown = pilot_twin.fly_plain(ep, scripted_order)
    return ep, copies, flown


class AtPoint:
    """Mixin: the state when the pilot first checks it is alive, right after the coast to the
    order's point (both pilots check there first)."""
    def _alive(self, episode):
        if not hasattr(self, "at_point"):
            self.at_point = state(episode)
        return super()._alive(episode)


class ScriptedAtPoint(AtPoint, ScriptedPilot):
    pass


class LearnedAtPoint(AtPoint, LearnedPilot):
    pass


def full_throttle(obs):
    return np.array([0.5, 1.0])


class TestBranches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ep, cls.copies, cls.flown = plain()

    def test_the_plain_run_keeps_one_copy_per_decision(self):
        self.assertEqual(len(self.copies), self.ep.decisions)
        self.assertEqual(self.flown, [0, 1, 2, 3])
        for i, (before, _) in enumerate(self.copies):
            self.assertEqual(before.decisions, i)

    def test_the_plain_run_is_a_scripted_pilots_episode(self):
        """`fly_plain` changes nothing in the flight: it is `fly` with `ScriptedPilot`."""
        ref = fly(new_episode("hardest", SEED, pilot=ScriptedPilot()), scripted_order)
        self.assertEqual(state(self.ep), state(ref))

    def test_the_scripted_branch_reproduces_the_plain_run(self):
        """For every k: the scripted pilot at k, from the copy, ends bit for bit where the plain run
        ended. (The learned slot filled with the scripted pilot is the plain run.)"""
        for k in self.flown:
            before, action = self.copies[k]
            b = pilot_twin.branch(before, action, ScriptedPilot(), scripted_order)
            self.assertEqual(state(b), state(self.ep), f"k={k}")

    def test_with_a_random_start_attitude_too(self):
        ep, copies, flown = plain(attitude=2.0)
        before, action = copies[flown[0]]
        self.assertEqual(state(pilot_twin.branch(before, action, ScriptedPilot(), scripted_order)), state(ep))

    def test_the_branches_are_the_same_up_to_the_orders_point(self):
        """Both branches leave the same copy, which the branches do not change, and the learned
        and scripted pilots coast to order k's point the same way (the lead turn is the same)."""
        for k in self.flown:
            before, action = self.copies[k]
            untouched = state(before)
            s, l = ScriptedAtPoint(), LearnedAtPoint(full_throttle)
            pilot_twin.branch(before, action, s, scripted_order)
            pilot_twin.branch(before, action, l, scripted_order)
            self.assertEqual(state(before), untouched, f"k={k}")
            self.assertEqual(s.at_point, l.at_point, f"k={k}")

    def test_the_learned_branch_differs_only_from_k(self):
        k = self.flown[1]
        before, action = self.copies[k]
        lp = LearnedPilot(full_throttle)
        b = pilot_twin.branch(before, action, lp, scripted_order)
        self.assertEqual(len(lp.orders), 1)  # the learned pilot flew order k alone
        self.assertEqual(b.burns[:k], self.ep.burns[:k])
        self.assertNotEqual(state(b), state(self.ep))

    def test_a_perturbation_changes_order_k_alone(self):
        k = self.flown[0]
        before, action = self.copies[k]
        seen = []

        class Seen(ScriptedPilot):
            def fly(self, episode, nu, dv, angle):
                seen.append((dv, angle))
                return super().fly(episode, nu, dv, angle)

        pilot_twin.branch(before, action, Seen(), scripted_order, 1.2, 0.1)
        dv0 = self.ep.burns[k][1]
        self.assertAlmostEqual(seen[0][0], 1.2 * dv0)
        self.assertEqual(len(seen), 1)  # later orders go to the scripted pilot, unchanged


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ep, cls.copies, cls.flown = plain()

    def test_on_target_costs_its_delta_v(self):
        self.assertEqual(self.ep.outcome, "on_target")
        self.assertEqual(pilot_twin.outcome_cost_mps(self.ep), float(self.ep.ship.dv_spent_mps))
        self.assertEqual(pilot_twin.twin_score(self.ep, self.ep), 0.0)

    def test_a_crash_costs_the_most(self):
        before, action = self.copies[0]
        never = LearnedPilot(lambda obs: np.array([0.5, 0.0]))  # never burns: falls back
        b = pilot_twin.branch(before, action, never, scripted_order)
        self.assertNotEqual(b.outcome, "on_target")
        if b.ship.crashed:
            self.assertEqual(pilot_twin.outcome_cost_mps(b),
                             float(b.ship.dv_spent_mps) + pilot_twin.MISS_MPS + DV_MAX_MPS)
        self.assertEqual(pilot_twin.twin_score(b, self.ep), -pilot_twin.CAP)
        self.assertEqual(pilot_twin.twin_score(self.ep, b), pilot_twin.CAP)

    def test_a_miss_costs_more_than_its_delta_v_to_target(self):
        """Off target: MISS_MPS on top of the Δv spent and the Δv still needed, so a pass beats a
        near miss by MISS_MPS less the Δv difference. The episode after its first order, priced as
        if it ended there (bound, off target)."""
        from ksp_sim.helmsman import dv_to_target_mps
        mid = copy.deepcopy(self.copies[1][0])
        self.assertNotEqual(mid.outcome, "on_target")
        self.assertFalse(mid.ship.crashed)
        to_go = dv_to_target_mps(mid.ship, mid.planet, mid.target_alt_m)
        self.assertGreater(to_go, 0.0)
        cost = float(mid.ship.dv_spent_mps) + pilot_twin.MISS_MPS + to_go
        self.assertAlmostEqual(pilot_twin.outcome_cost_mps(mid), cost)
        self.assertAlmostEqual(pilot_twin.twin_score(mid, self.ep),
                               max((pilot_twin.outcome_cost_mps(self.ep) - cost) / pilot_twin.SCALE_MPS, -pilot_twin.CAP))


class TestCollect(unittest.TestCase):
    def config(self, **kw):
        from ksp_sim.rl.train_pilot import PilotConfig
        return PilotConfig(scripted_share=1.0, episodes_per_epoch=3, scheme="twin", **kw)

    def policy(self):
        rng = np.random.default_rng(3)
        w = rng.normal(0.0, 0.3, (12, 2))

        def f(obs):
            return 1.0 / (1.0 + np.exp(-(np.asarray(obs) @ w))), 0.0
        return f

    def test_one_order_per_episode_and_the_same_from_the_same_seed(self):
        from ksp_sim.rl.train_pilot import TWIN_FIELDS, collect
        runs = []
        for _ in range(2):
            batch, stats = collect(self.policy(), self.config(), 0, np.random.default_rng(5), [])
            runs.append((batch, stats))
        (b1, s1), (b2, s2) = runs
        for key in b1:
            np.testing.assert_array_equal(b1[key], b2[key])
        import json
        self.assertEqual(json.dumps(s1, sort_keys=True), json.dumps(s2, sort_keys=True))
        self.assertEqual(s1["orders"] + s1["skipped"], 3)
        self.assertEqual(s1["decisions"], len(b1["obs"]))
        for key in TWIN_FIELDS:
            self.assertIn(key, s1)

    def test_the_scheme_is_checked(self):
        from ksp_sim.rl.train_pilot import SCHEMES, PilotConfig, metric_fields, METRIC_FIELDS, TWIN_FIELDS
        self.assertEqual(SCHEMES, ("every-order", "twin"))
        self.assertEqual(PilotConfig(scripted_share=1.0).scheme, "every-order")
        with self.assertRaises(ValueError):
            PilotConfig(scripted_share=1.0, scheme="half")
        self.assertEqual(metric_fields(PilotConfig(scripted_share=1.0)), METRIC_FIELDS)
        self.assertEqual(metric_fields(self.config()), METRIC_FIELDS + TWIN_FIELDS)


@pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
class TestTrainerTwin(unittest.TestCase):
    def test_an_epoch_runs_and_the_scheme_travels_from_the_command_line(self):
        import csv
        import json
        import os
        import tempfile
        from ksp_sim.rl.train_pilot import TWIN_FIELDS, METRIC_FIELDS, main
        with tempfile.TemporaryDirectory() as d:
            main(["--run-dir", d, "--scripted-share", "1.0", "--epochs", "1", "--episodes-per-epoch", "2",
                  "--hidden", "16", "--scheme", "twin", "--no-eval"])
            self.assertEqual(json.load(open(os.path.join(d, "config.json")))["scheme"], "twin")
            rows = list(csv.reader(open(os.path.join(d, "metrics.csv"))))
            self.assertEqual(rows[0], METRIC_FIELDS + TWIN_FIELDS)
            self.assertEqual(len(rows), 2)
        with self.assertRaises(SystemExit):
            main(["--run-dir", "unused", "--scheme", "half"])


if __name__ == "__main__":
    unittest.main()

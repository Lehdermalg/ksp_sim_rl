"""`tools/evaluate_class.py`, the direction arm's class evaluation (#99): its 64 starts are the
named ones, disjoint from training and from Gate 0a, and it flies any policy to a result."""

import importlib.util
import os
import unittest

import numpy as np

from tests.test_helmsman import same_burns

_TOOL = os.path.join(os.path.dirname(__file__), os.pardir, "tools", "evaluate_class.py")


def _tool():
    spec = importlib.util.spec_from_file_location("evaluate_class", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestClassEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = _tool()

    def test_class_seeds_are_the_named_ones(self):
        self.assertEqual(self.tool.find_class_seeds(), self.tool.CLASS_SEEDS)
        self.assertEqual(len(set(self.tool.CLASS_SEEDS)), 64)

    def test_class_seeds_are_disjoint_from_training_and_gate_0a(self):
        # training: env seed = seed x 100000 + 1000 x epoch + episode, seeds 1-8, 300 x 64
        last_training_seed = 8 * 100000 + 1000 * 299 + 63
        for s in self.tool.CLASS_SEEDS:
            self.assertGreater(s, last_training_seed)
            self.assertFalse(424242 <= s <= 424249)

    def test_every_class_start_begins_at_105_km_or_above(self):
        from ksp_sim.rl.train_helmsman import new_episode
        for s in self.tool.CLASS_SEEDS:
            ep = new_episode("hardest", s)
            self.assertGreaterEqual((ep.ship.r_apoapsis - ep.planet.radius_m) / 1e3, 105.0)

    def test_flies_a_policy_and_counts(self):
        """A stub that orders 20 m/s straight back at the periapsis, then "done": the census
        sees retrograde orders, under either direction encoding."""
        for direction, u in (("vector", [0.0, 0.25, 0.1, 0.5]), ("angle", [0.0, 0.25, 0.0])):
            calls = []

            def policy(obs):
                calls.append(1)
                return np.array(u if len(calls) % 2 else [0.0, 0.0] + u[2:])  # burn, then "done"
            opts = dict(reward="dv", dv_encoding="squared", decisions_max=10, done_output=False,
                        observe_clock=False, direction_encoding=direction)
            out = self.tool.evaluate_class(policy, "kepler", opts)
            self.assertEqual(out["class"]["episodes"], 64)
            self.assertEqual(out["census"]["class"]["retrograde_abs_gt_90"], out["census"]["class"]["orders_ge_1mps"])
            self.assertGreater(out["census"]["class"]["orders_ge_1mps"], 0)
            self.assertIn("cross_check", out)
            if direction == "vector":
                self.assertAlmostEqual(out["census"]["class"]["vector_length_median"], 0.4)  # u2 = 0.1
                self.assertEqual(out["census"]["class"]["vector_length_lt_0_05"], 0)
            else:
                self.assertNotIn("vector_length_median", out["census"]["class"])

    def test_lowering_seeds_are_the_named_ones(self):
        """#102's second evaluation: 16 named starts in each of six subclasses, all needing
        lowering, each in its subclass, disjoint from the first evaluation, training and Gate 0a."""
        from ksp_sim.rl.train_helmsman import OVERSAMPLE_FROM, needs_lowering, start_apsides_km
        t = self.tool
        self.assertEqual(t.find_lowering_seeds(), t.LOWERING_SEEDS)
        seeds = [s for k in t.LOWERING_SUBCLASSES for s in t.LOWERING_SEEDS[k]]
        self.assertEqual(len(set(seeds)), 96)
        for k, v in t.LOWERING_SEEDS.items():
            for s in v:
                apo, pe = start_apsides_km(s)
                self.assertTrue(needs_lowering(apo, pe))
                self.assertEqual(t.lowering_subclass(apo, pe), k)
        self.assertFalse(set(seeds) & set(t.CLASS_SEEDS))
        last_training_seed = 8 * 100000 + 1000 * 299 + 63
        self.assertTrue(all(last_training_seed < s < OVERSAMPLE_FROM and not 424242 <= s <= 424249 for s in seeds))

    def test_scripted_helmsman_flies_every_lowering_start(self):
        """Scripted first (CLAUDE.md, Verification): the scripted helmsman puts all 96 starts of
        the needs-lowering evaluation on target, every subclass, on both coasts, under the arm's
        options (vector encoding, squared, 10 decisions)."""
        from ksp_sim.helmsman import fly, scripted_order
        from ksp_sim.rl.train_helmsman import new_episode
        for coast in ("kepler", "verlet"):
            for k, seeds in self.tool.LOWERING_SEEDS.items():
                for s in seeds:
                    ep = new_episode("hardest", s, reward="dv", dv_encoding="squared", decisions_max=10,
                                     coast=coast, direction_encoding="vector")
                    fly(ep, scripted_order)
                    self.assertEqual(ep.outcome, "on_target", (coast, k, s))

    def test_scripted_helmsman_flies_every_lowering_start_through_named_intents(self):
        """Scripted first for the named-intents arm (#107): through the intents, the scripted
        helmsman puts all 96 needs-lowering starts on target on both coasts, with the same burns
        as through the vector action (to rounding), and names every burn (no free burn)."""
        from ksp_sim.helmsman import fly, scripted_order
        from ksp_sim.rl.train_helmsman import new_episode
        opts = dict(reward="dv", dv_encoding="squared", decisions_max=10, direction_encoding="vector")
        for coast in ("kepler", "verlet"):
            for k, seeds in self.tool.LOWERING_SEEDS.items():
                for s in seeds:
                    plain = fly(new_episode("hardest", s, coast=coast, **opts), scripted_order)
                    named = fly(new_episode("hardest", s, coast=coast, intents=True, **opts), scripted_order)
                    self.assertEqual(named.outcome, "on_target", (coast, k, s))
                    same_burns(self, named.burns, plain.burns)
                    self.assertNotIn("free", named.intent_log)

    def test_the_census_counts_intents(self):
        """A stub that lowers the apoapsis by 20 m/s, then claims "done": every order of 1 m/s or
        more is "lower_apoapsis" and retrograde, the stops are counted apart and never as orders
        (their u1 is not a burn), and without intents the census has no intent count."""
        from ksp_sim.helmsman import INTENTS, Burn, encode
        opts = dict(reward="dv", dv_encoding="squared", decisions_max=10, done_output=False,
                    observe_clock=False, direction_encoding="vector", intents=True)
        lower = encode(Burn(0.0, 20.0, 0.0, intent="lower_apoapsis"), "squared", direction_encoding="vector",
                       intents=True)
        stop = encode(Burn(0.0, 0.0, 0.0), "squared", direction_encoding="vector", intents=True)
        stop[1] = 0.8  # u1 would be 640 m/s; a "done" is still no order
        calls = []

        def policy(obs):
            calls.append(1)
            return lower if len(calls) % 2 else stop
        out = self.tool.evaluate_lowering(policy, "kepler", opts)
        c = out["census"]
        self.assertEqual(set(c["intents"]), set(INTENTS) - {"done"})   # burns only: "done" flies nothing
        self.assertEqual(c["decisions_by_intent"]["done"], 96)              # each episode's stop
        self.assertEqual(c["decisions_by_intent"]["lower_apoapsis"], 96)
        self.assertEqual(c["intents"]["lower_apoapsis"], c["orders_ge_1mps"])
        self.assertEqual(c["retrograde_abs_gt_90"], c["orders_ge_1mps"])
        self.assertGreater(c["orders_ge_1mps"], 0)
        self.assertEqual(self.tool.flown_options(dict(reward="dv", dv_encoding="squared", decisions_max=10))["intents"],
                         False)

    def test_lowering_evaluation_flies_and_counts(self):
        calls = []

        def policy(obs):
            calls.append(1)
            return np.array([0.0, 0.25, 0.1, 0.5] if len(calls) % 2 else [0.0, 0.0, 0.1, 0.5])
        opts = dict(reward="dv", dv_encoding="squared", decisions_max=10, done_output=False,
                    observe_clock=False, direction_encoding="vector")
        out = self.tool.evaluate_lowering(policy, "kepler", opts)
        self.assertEqual(out["lowering"]["episodes"], 96)
        self.assertEqual(set(out["lowering"]["per_subclass"]), set(self.tool.LOWERING_SUBCLASSES))
        self.assertEqual(sum(out["lowering"]["per_subclass"].values()), out["lowering"]["on_target"])
        self.assertEqual(out["lowering"]["sma_70_75"]["episodes"], 5)  # all in apo80-105/pe<70
        self.assertLessEqual(out["lowering"]["sma_70_75"]["on_target"], out["lowering"]["per_subclass"]["apo80-105/pe<70"])
        self.assertEqual(out["census"]["retrograde_abs_gt_90"], out["census"]["orders_ge_1mps"])
        self.assertIn("cross_check", out)

    def test_orders_record_how_far_ahead_their_point_lay_and_what_became_of_them(self):
        """#108, the owner's point on the free burn: its u0 is an absolute anomaly, so an order
        for a point just behind the vehicle waits nearly an orbit. A stub orders a free burn
        0.1 rad behind the apoapsis where a hardest start begins: the wait is recorded as about
        354 degrees, the census counts it over half an orbit, and the order is either flown or
        the episode's end is recorded. A named apsis within NOW_TOL_RAD waits 0."""
        import math
        from ksp_sim.helmsman import Burn, encode
        behind = encode(Burn(math.pi - 0.1, 20.0, 0.0), "squared", direction_encoding="vector", intents=True)
        at_apo = encode(Burn(0.0, 20.0, 0.0, intent="raise_periapsis"), "squared", direction_encoding="vector",
                        intents=True)
        opts = dict(reward="dv", dv_encoding="squared", decisions_max=1, done_output=False, observe_clock=False,
                    direction_encoding="vector", intents=True)
        ep, orders = self.tool.fly(lambda obs: behind, 424242, "kepler", opts)
        o = orders[0]
        self.assertAlmostEqual(o["wait_deg"], 360.0 - math.degrees(0.1), delta=0.5)
        self.assertGreater(o["dv_needed_mps"], 0.0)
        self.assertIn("flown", o)
        if not o["flown"]:
            self.assertIn(o["ended_by"], ("crash", "clock"))
        c = self.tool.census([orders])
        self.assertEqual((c["free_orders"]["orders"], c["free_orders"]["wait_over_half_orbit"]), (1, 1))
        _, orders = self.tool.fly(lambda obs: at_apo, 424242, "kepler", opts)
        self.assertEqual((orders[0]["wait_deg"], orders[0]["flown"]), (0.0, True))
        self.assertNotIn("free_orders", self.tool.census([orders]))  # a named order is not a free one

    def test_sizes_compare_what_was_ordered_with_what_was_needed(self):
        e = lambda outcome, spent, orders: {"outcome": outcome, "dv_spent_mps": spent, "orders": orders}
        o = lambda dv, need, **k: {"dv_mps": dv, "dv_needed_mps": need, **k}
        eps = [e("on_target", 120.0, [o(100.0, 100.0), o(15.0, 12.0), o(3.0, 4.0), o(0.0, 0.5, done=True)]),
               e("on_target", 60.0, [o(50.0, 50.0), o(0.5, 1.0)]),
               e("stable", 10.0, [o(10.0, 30.0)])]
        z = self.tool.sizes(eps)
        self.assertEqual((z["episodes"], z["orders"]), (2, 5))                    # the stop is no order
        self.assertAlmostEqual(z["spent_over_needed_median"], (1.2 + 1.2) / 2)
        self.assertEqual(z["orders_by_size_mps"]["0-1"], 1)
        self.assertEqual(z["orders_by_size_mps"]["2-5"], 1)
        self.assertEqual(z["orders_by_size_mps"]["10-20"], 1)
        self.assertEqual(sum(z["orders_by_size_mps"].values()), 5)
        self.assertEqual(self.tool.sizes([eps[2]]), {"episodes": 0})

    def test_flown_options_require_the_training_options(self):
        """A config without `decisions_max` (or `reward`, `dv_encoding`) is refused, not flown
        under a default it never trained with; the later flags default to off."""
        cfg = dict(reward="dv", dv_encoding="squared", decisions_max=10)
        self.assertEqual(self.tool.flown_options(cfg)["direction_encoding"], "angle")
        self.assertEqual(self.tool.flown_options(cfg)["decisions_max"], 10)
        for k in cfg:
            with self.assertRaises(KeyError):
                self.tool.flown_options({x: v for x, v in cfg.items() if x != k})


if __name__ == "__main__":
    unittest.main()

"""`tools/continue_done.py`, the "continue" test (#108, C5 link 16): where a policy claims "done"
off target, the scripted helmsman flies a copy of the episode on, and the two rewards compare."""

import importlib.util
import os
import unittest

_TOOL = os.path.join(os.path.dirname(__file__), os.pardir, "tools", "continue_done.py")
OPTS = dict(reward="dv", dv_encoding="squared", decisions_max=10, done_output=False, observe_clock=False,
            direction_encoding="vector", intents=True)


def _tool():
    spec = importlib.util.spec_from_file_location("continue_done", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestContinueDone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = _tool()
        from ksp_sim.helmsman import Burn, encode
        cls.stop = encode(Burn(0.0, 0.0, 0.0, done=True, intent="done"), "squared", direction_encoding="vector",
                          intents=True)

    def test_a_stop_off_target_is_continued_by_the_scripted_helmsman(self):
        """424249 starts at 118 x 65 km, decaying: a policy that stops at once takes the reward of a
        decaying orbit coasted to 4000 s; the scripted helmsman, flown on from the same state,
        reaches the target, and the original episode's reward is the one a plain stop gets."""
        from ksp_sim.rl.train_helmsman import new_episode
        rec = self.tool.fly(lambda obs: self.stop, 424249, "kepler", OPTS)
        plain = new_episode("hardest", 424249, coast="kepler", **OPTS)
        self.assertAlmostEqual(rec["taken"]["reward"], round(plain.step(self.stop), 4))
        self.assertEqual((rec["at_done"]["outcome"], rec["at_done"]["decisions"]), ("decaying", 0))
        for key in ("continued", "continued_no_cap"):
            self.assertEqual(rec[key]["outcome"], "on_target")
            self.assertGreater(rec[key]["reward"] - rec["taken"]["reward"], self.tool.GAIN_PAYS)
            self.assertGreater(rec[key]["dv_more_mps"], 0.0)

    def test_a_policy_that_never_stops_off_target_has_no_record(self):
        """The scripted helmsman as the policy (it reads the tool's own episode) stops only on
        target, so there is nothing to continue."""
        from ksp_sim.helmsman import scripted_order
        made, orig = [], self.tool.new_episode

        def keep(*a, **k):
            made.append(orig(*a, **k))
            return made[-1]
        self.tool.new_episode = keep
        try:
            self.assertIsNone(self.tool.fly(lambda obs: scripted_order(made[-1]), 424242, "kepler", OPTS))
        finally:
            self.tool.new_episode = orig
        self.assertEqual(made[-1].outcome, "on_target")

    def test_tally(self):
        r = lambda taken, cont, out: {"taken": {"reward": taken, "outcome": "decaying"},  # noqa: E731
                                      "continued": {"reward": cont, "outcome": out, "ended_by": "done"}}
        t = self.tool.tally([r(0.4, 0.9, "on_target"), r(0.8, 0.85, "stable"), r(0.5, 0.3, "decaying")])
        self.assertEqual((t["episodes"], t["gain_ge_0_1"], t["gain_lt_0"], t["continued_on_target"]), (3, 1, 1, 1))
        self.assertAlmostEqual(t["gain_median"], 0.05)
        self.assertEqual(self.tool.tally([]), {"episodes": 0})


if __name__ == "__main__":
    unittest.main()

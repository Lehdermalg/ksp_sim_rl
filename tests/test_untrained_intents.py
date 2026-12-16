"""`tools/untrained_intents.py` (#107): the untrained helmsman's intent shares, measured before
any run of the named-intents arm."""

import importlib.util
import math
import os
import unittest

import numpy as np
import pytest

_TOOL = os.path.join(os.path.dirname(__file__), os.pardir, "tools", "untrained_intents.py")


def _tool():
    spec = importlib.util.spec_from_file_location("untrained_intents", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestUntrainedIntents(unittest.TestCase):
    def test_probabilities_follow_the_scores(self):
        t = _tool()
        rng = np.random.default_rng(0)
        even = t.intent_probabilities(np.full(6, 0.5), 0.05, rng, 20000)
        self.assertAlmostEqual(float(even.sum()), 1.0)
        self.assertTrue(np.all(np.abs(even - 1 / 6) < 0.02))
        lean = t.intent_probabilities(np.array([0.5, 0.5, 0.6, 0.5, 0.5, 0.5]), 0.05, rng, 20000)
        self.assertGreater(lean[2], 0.5)                     # 2 sigma ahead: most of the picks
        self.assertEqual(int(np.argmax(t.intent_probabilities(np.array([0.5, 0.5, 0.6, 0.5, 0.5, 0.5]), 1e-9, rng, 10))), 2)

    def test_fates(self):
        """What becomes of a named burn: flown at its apsis; flown early, where the coast stops in
        the air (#109); or nothing flown, on a crash, on the clock, or for 0 m/s."""
        from ksp_sim.environment import Environment
        from ksp_sim.helmsman import Burn, HelmsmanEpisode, encode
        t = _tool()

        def ep(start_km, other_km, episode_s=4000.0):
            env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=0,
                              start_alt_m=start_km * 1e3, start_other_apsis_alt_m=other_km * 1e3)
            return HelmsmanEpisode.from_environment(env, reward="dv", dv_encoding="squared", decisions_max=10,
                                                    coast="kepler", direction_encoding="vector", intents=True,
                                                    episode_s=episode_s)
        u = lambda name, dv: encode(Burn(0.0, dv, 0.0, intent=name), "squared", direction_encoding="vector",
                                    intents=True)
        self.assertEqual(t.step_with_fate(ep(100, 130), u("lower_apoapsis", 8.0)), ("lower_apoapsis", "at_apsis"))
        self.assertEqual(t.step_with_fate(ep(100, 130), u("raise_periapsis", 8.0)), ("raise_periapsis", "at_apsis"))
        self.assertEqual(t.step_with_fate(ep(75, -300), u("lower_apoapsis", 8.0)), ("lower_apoapsis", "early"))
        self.assertEqual(t.step_with_fate(ep(10, -590), u("raise_apoapsis", 8.0)), ("raise_apoapsis", "crash"))
        self.assertEqual(t.step_with_fate(ep(100, 130, 300.0), u("raise_periapsis", 8.0)), ("raise_periapsis", "clock"))
        self.assertEqual(t.step_with_fate(ep(100, 100), u("raise_periapsis", 8.0)), ("raise_periapsis", "now"))
        self.assertEqual(t.step_with_fate(ep(100, 130), u("done", 0.0)), ("done", None))
        free = encode(Burn(math.pi, 8.0, 0.0), "squared", direction_encoding="vector", intents=True)
        self.assertEqual(t.step_with_fate(ep(100, 130), free), ("free", "flown"))
        zero = u("lower_apoapsis", 8.0)
        zero[1] = 0.0
        self.assertEqual(t.step_with_fate(ep(100, 130), zero), ("lower_apoapsis", "zero"))
        e = ep(100, 130)
        t.step_with_fate(e, u("lower_apoapsis", 8.0))
        self.assertNotIn("burn", vars(e))  # the wrapper is gone

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_measures_one_seed(self):
        from ksp_sim.helmsman import INTENTS
        r = _tool().measure(1, {"some": lambda seed: [424242, 424243]}, draws=500)["some"]
        self.assertEqual(r["starts"], 2)
        self.assertAlmostEqual(sum(r["first_decision"]["mean"].values()), 1.0, places=6)
        self.assertEqual(sum(r["sigma_0"].values()), 2)
        self.assertEqual(set(r["rollouts"]["decisions"]), set(INTENTS))
        self.assertGreater(sum(r["rollouts"]["decisions"].values()), 0)
        burns = sum(v for k, v in r["rollouts"]["decisions"].items() if k != "done")
        self.assertEqual(sum(sum(f.values()) for f in r["rollouts"]["fates"].values()), burns)


if __name__ == "__main__":
    unittest.main()

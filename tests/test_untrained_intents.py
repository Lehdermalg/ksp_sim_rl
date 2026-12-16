"""`tools/untrained_intents.py` (#107): the untrained helmsman's intent shares, measured before
any run of the named-intents arm."""

import importlib.util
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
        even = t.intent_probabilities(np.full(5, 0.5), 0.05, rng, 20000)
        self.assertAlmostEqual(float(even.sum()), 1.0)
        self.assertTrue(np.all(np.abs(even - 0.2) < 0.02))
        lean = t.intent_probabilities(np.array([0.5, 0.5, 0.6, 0.5, 0.5]), 0.05, rng, 20000)
        self.assertGreater(lean[2], 0.5)                     # 2 sigma ahead: most of the picks
        self.assertEqual(int(np.argmax(t.intent_probabilities(np.array([0.5, 0.5, 0.6, 0.5, 0.5]), 1e-9, rng, 10))), 2)

    @pytest.mark.tf  # imports TensorFlow; CI runs this in the rl job
    def test_measures_one_seed(self):
        from ksp_sim.helmsman import INTENTS
        r = _tool().measure(1, [424242, 424243], draws=500)
        self.assertEqual(r["starts"], 2)
        self.assertAlmostEqual(sum(r["first_decision"]["mean"].values()), 1.0, places=6)
        self.assertEqual(sum(r["sigma_0"].values()), 2)
        self.assertEqual(set(r["rollouts"]), set(INTENTS) | {"done"})
        self.assertGreater(sum(r["rollouts"].values()), 0)


if __name__ == "__main__":
    unittest.main()

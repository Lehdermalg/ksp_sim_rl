"""Figures: they render headless, and they leave the caller's matplotlib alone."""

import csv
import os
import tempfile
import unittest

try:
    import matplotlib
except ImportError:  # the viz extra is optional
    matplotlib = None


@unittest.skipIf(matplotlib is None, "needs the viz extra")
class TestTrainingCurves(unittest.TestCase):
    FIELDS = ["epoch", "mean_step_reward", "policy_loss", "value_loss", "mean_length"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = os.path.join(self.tmp.name, "run")
        os.makedirs(self.run_dir)
        with open(os.path.join(self.run_dir, "metrics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.FIELDS)
            for e in range(5):
                w.writerow([e, 0.1 * e, 0.01, 0.5 / (e + 1), 300 + 10 * e])
        self.backend = matplotlib.get_backend()

    def tearDown(self):
        matplotlib.use(self.backend)
        self.tmp.cleanup()

    def test_plot_leaves_the_backend_alone(self):
        """REGRESSION (#19): plot() called matplotlib.use("Agg") on every call. In a notebook
        that replaced the inline backend, and every plt.show() after the first training plot
        showed nothing. Any backend other than Agg stands in for the notebook's here."""
        from ksp_sim.rl.plot import plot

        matplotlib.use("svg")
        out = plot([self.run_dir], os.path.join(self.tmp.name, "curves.png"))
        self.assertEqual(matplotlib.get_backend(), "svg")
        self.assertGreater(os.path.getsize(out), 0)


if __name__ == "__main__":
    unittest.main()

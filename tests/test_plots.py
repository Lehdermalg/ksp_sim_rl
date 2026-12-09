"""Figures: they render headless, and they leave the caller's matplotlib alone."""

import csv
import io
import os
import tempfile
import unittest

import numpy as np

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


@unittest.skipIf(matplotlib is None, "needs the viz extra")
class TestFlightFigure(unittest.TestCase):
    """`Environment.plot_graphs` for both tasks, rendered with the Agg backend."""

    @classmethod
    def setUpClass(cls):
        from ksp_sim.baselines import run_scripted_episode, run_scripted_mission

        cls.mission = run_scripted_mission(dt=0.5, max_steps=1200, verbose=False)
        cls.circularise = run_scripted_episode(dt=1.0, max_steps=300, verbose=False)

    def setUp(self):
        self.backend = matplotlib.get_backend()
        matplotlib.use("Agg")

    def tearDown(self):
        matplotlib.use(self.backend)

    def test_renders_both_tasks(self):
        import matplotlib.pyplot as plt

        for env in (self.mission, self.circularise):
            fig = env.plot_graphs(show=False)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=40)
            plt.close(fig)
            self.assertGreater(buf.tell(), 0)
            # trajectory, launch inset (mission only), orbit, zoom, attitude, throttle + 2 twins
            self.assertGreaterEqual(len(fig.axes), 7)

    def test_records_every_step(self):
        """REGRESSION (#19): rows were recorded every 5 s, so 0.5 s burns barely showed."""
        self.assertEqual(len(self.mission.rows), 1200)
        self.assertEqual(len(self.circularise.rows), 300)
        self.assertEqual(len(self.mission.row_phases), 1200)
        self.assertEqual(self.mission.row_phases[0], "ascent")
        self.assertIsNone(self.circularise.row_phases[0])

    def test_angle_breaks_at_the_wrap(self):
        """A 14 deg turn from 168 to -178 deg must not be drawn as a 346 deg line."""
        from ksp_sim.flightplot import _unwrapped_gaps

        a = _unwrapped_gaps(np.array([160.0, 168.0, -178.0, -170.0]))
        np.testing.assert_array_equal(a[[0, 1, 3]], [160.0, 168.0, -170.0])
        self.assertTrue(np.isnan(a[2]))


if __name__ == "__main__":
    unittest.main()

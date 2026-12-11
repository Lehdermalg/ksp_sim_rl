"""The actor-critic network, its losses, and the training entry points. Needs TensorFlow
(`pip install -e ".[rl]"`); skipped without it."""

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from ksp_sim.controls import gaussian_log_prob_np  # noqa: E402
from ksp_sim.environment import Environment  # noqa: E402
from ksp_sim.rl import model as rl_model  # noqa: E402
from ksp_sim.rl.config import TrainConfig  # noqa: E402
from ksp_sim.rl.evaluate import evaluate, main as evaluate_main  # noqa: E402
from ksp_sim.rl.model import build_model, gaussian_log_prob_tf  # noqa: E402
from ksp_sim.rl.train import train  # noqa: E402

pytestmark = pytest.mark.tf

SMOKE = os.path.join(os.path.dirname(__file__), "..", "configs", "smoke.toml")


class TestNetwork(unittest.TestCase):
    def test_model_emits_policy_and_value(self):
        m = build_model()
        mu, value = m(np.zeros((5, Environment.OBS_DIM), dtype="float32"))
        self.assertEqual(tuple(mu.shape), (5, 2))
        self.assertEqual(tuple(value.shape), (5, 1))
        self.assertTrue(np.all((mu.numpy() >= 0.0) & (mu.numpy() <= 1.0)))

    def test_numpy_and_tf_agree(self):
        mu = np.array([[0.3, 0.7]], dtype=np.float32)
        act = np.array([[0.35, 0.55]], dtype=np.float32)
        np.testing.assert_allclose(
            gaussian_log_prob_tf(tf.constant(mu), 0.2, tf.constant(act)).numpy(),
            gaussian_log_prob_np(mu, 0.2, act),
            rtol=1e-5,
        )



class TestTrainingStep(unittest.TestCase):
    def test_gradients_are_finite_and_nonzero(self):
        m = build_model()
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(64, Environment.OBS_DIM)).astype("float32")
        mu = m(obs)[0].numpy()
        actions = np.clip(mu + 0.2 * rng.normal(size=mu.shape), 0, 1).astype("float32")
        adv = rng.normal(size=(64,)).astype("float32")

        vtar = rng.normal(size=(64,)).astype("float32")

        # the combined loss actually used in training: policy + value, so the critic head
        # receives a gradient too
        with tf.GradientTape() as tape:
            pred, value = m(obs, training=True)
            logp = tf.reduce_sum(gaussian_log_prob_tf(pred, 0.2, actions), axis=1)
            policy_loss = -tf.reduce_mean(logp * adv)
            value_loss = tf.reduce_mean(tf.square(tf.squeeze(value, axis=1) - vtar))
            loss = policy_loss + 0.5 * value_loss
        grads = tape.gradient(loss, m.trainable_variables)

        self.assertTrue(np.isfinite(float(loss)))
        self.assertLess(abs(float(policy_loss)), 100.0, "REGRESSION: v18 policy loss reached 2.1e5")
        for var, g in zip(m.trainable_variables, grads):
            self.assertIsNotNone(g, f"no gradient for {var.name}")
            self.assertTrue(np.all(np.isfinite(g.numpy())), f"non-finite gradient for {var.name}")
        self.assertGreater(sum(float(tf.reduce_sum(tf.abs(g))) for g in grads), 0.0)

    def test_ppo_ratio_is_one_before_any_update(self):
        m = build_model()
        rng = np.random.default_rng(1)
        obs = rng.normal(size=(32, Environment.OBS_DIM)).astype("float32")
        mu = m(obs)[0].numpy()
        actions = np.clip(mu + 0.2 * rng.normal(size=mu.shape), 0, 1).astype("float32")
        old_logp = np.sum(gaussian_log_prob_np(mu, 0.2, actions), axis=1)
        new_logp = tf.reduce_sum(gaussian_log_prob_tf(m(obs)[0], 0.2, actions), axis=1).numpy()
        np.testing.assert_allclose(np.exp(new_logp - old_logp), np.ones(32), rtol=1e-4)

    def test_policy_moves_towards_rewarded_actions(self):
        """One end-to-end sanity check: reward a fixed action and the mean should chase it."""
        m = build_model()
        opt = tf.keras.optimizers.Adam(learning_rate=1e-2)
        obs = np.zeros((32, Environment.OBS_DIM), dtype="float32")
        target = np.tile(np.array([[0.9, 0.1]], dtype="float32"), (32, 1))
        before = m(obs)[0].numpy().mean(axis=0)
        for _ in range(60):
            with tf.GradientTape() as tape:
                pred, _ = m(obs, training=True)
                logp = tf.reduce_sum(gaussian_log_prob_tf(pred, 0.2, target), axis=1)
                loss = -tf.reduce_mean(logp * tf.ones(32))
            opt.apply_gradients(zip(tape.gradient(loss, m.trainable_variables), m.trainable_variables))
        after = m(obs)[0].numpy().mean(axis=0)
        self.assertLess(abs(after[0] - 0.9), abs(before[0] - 0.9))
        self.assertLess(abs(after[1] - 0.1), abs(before[1] - 0.1))

    def test_ppo_surrogate_at_ratio_one(self):
        """Before any update the probability ratio is 1, so the clipped surrogate is exactly
        -mean(advantage)."""
        m = build_model()
        rng = np.random.default_rng(2)
        obs = rng.normal(size=(16, Environment.OBS_DIM)).astype("float32")
        mu = m(obs)[0].numpy()
        actions = np.clip(mu + 0.2 * rng.normal(size=mu.shape), 0, 1).astype("float32")
        old_logp = np.sum(gaussian_log_prob_np(mu, 0.2, actions), axis=1).astype("float32")
        adv = rng.normal(size=(16,)).astype("float32")
        vtar = np.zeros(16, dtype="float32")
        ppo, _ = rl_model.losses(m, obs, actions, old_logp, adv, vtar, 0.2, algo="ppo")
        rf, _ = rl_model.losses(m, obs, actions, old_logp, adv, vtar, 0.2, algo="reinforce")
        self.assertAlmostEqual(float(ppo), -float(np.mean(adv)), places=5)
        self.assertTrue(np.isfinite(float(rf)))


class TestEntryPoints(unittest.TestCase):
    def test_train_resume_evaluate(self):
        with tempfile.TemporaryDirectory() as run_dir:
            config = TrainConfig.load(SMOKE)
            train(config, run_dir, log=lambda *_: None)
            for name in ("config.json", "meta.json", "metrics.csv", "state.json", "latest.weights.h5"):
                self.assertTrue(os.path.exists(os.path.join(run_dir, name)), name)
            self.assertEqual(json.load(open(os.path.join(run_dir, "state.json")))["epoch"], config.epochs - 1)

            # a second train() on the same directory must refuse rather than overwrite
            with self.assertRaises(FileExistsError):
                train(config, run_dir, log=lambda *_: None)

            # resume extends the run
            longer = TrainConfig.load(os.path.join(run_dir, "config.json"), epochs=config.epochs + 1)
            train(longer, run_dir, resume=True, log=lambda *_: None)
            rows = open(os.path.join(run_dir, "metrics.csv")).read().strip().splitlines()
            self.assertEqual(len(rows), 1 + config.epochs + 1)

            summary = evaluate(run_dir, episodes=2, max_steps=40)
            self.assertEqual(len(summary["per_episode"]), 2)
            self.assertTrue(os.path.exists(os.path.join(run_dir, "eval-latest.json")))

            # on target (#36): per episode and counted, in the JSON and in the printed summary
            written = json.load(open(os.path.join(run_dir, "eval-latest.json")))
            self.assertEqual((written["band_km"], written["target_alt_km"]), (5.0, 75.0))
            self.assertEqual(written["on_target_orbits"], sum(e["on_target"] for e in written["per_episode"]))
            for e in written["per_episode"]:
                self.assertIsInstance(e["on_target"], bool)
                self.assertLessEqual(e["on_target"], e["stable_orbit"])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                evaluate_main([run_dir, "--episodes", "1", "--max-steps", "40", "--band-km", "7"])
            self.assertIn("on target (both apsides within 7 km of 75 km)", out.getvalue())

            # dV spent (#42): per episode, and min/median/max in the summary and the printout
            spent = [e["dv_spent_mps"] for e in written["per_episode"]]
            self.assertTrue(all(v >= 0.0 for v in spent))
            self.assertEqual(written["dv_spent_mps"],
                             {"min": min(spent), "median": round(float(np.median(spent)), 1), "max": max(spent)})
            self.assertIn("dV spent", out.getvalue())

            # --plot writes the figure: headless, plt.show() alone would show nothing
            try:
                import matplotlib
            except ImportError:  # the viz extra is optional
                return
            backend = matplotlib.get_backend()
            matplotlib.use("Agg")
            try:
                summary = evaluate(run_dir, episodes=1, max_steps=40, plot=True)
            finally:
                matplotlib.use(backend)
            self.assertEqual(summary["figure"], os.path.join(run_dir, "eval-latest-episode0.png"))
            self.assertGreater(os.path.getsize(summary["figure"]), 0)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_run(self):
        """REGRESSION (review of #20): `tf.random.set_seed` does not seed Keras 3's weight
        initialisers, so every run started from different weights whatever `--seed` said,
        and no run could be replayed or compared against another on one variable."""
        quiet = lambda *_: None  # noqa: E731
        runs = []
        for _ in range(2):
            run_dir = tempfile.mkdtemp()
            train(TrainConfig.load(SMOKE), run_dir, log=quiet)
            with open(os.path.join(run_dir, "metrics.csv"), newline="") as f:
                rows = [{k: v for k, v in r.items() if k != "seconds"} for r in csv.DictReader(f)]
            model = build_model(hidden=TrainConfig.load(SMOKE).hidden, layers=TrainConfig.load(SMOKE).layers)
            model.load_weights(os.path.join(run_dir, "latest.weights.h5"))
            runs.append((rows, model.get_weights()))
        (rows_a, w_a), (rows_b, w_b) = runs
        self.assertEqual(rows_a, rows_b, "metrics differ between two runs with the same seeds")
        for a, b in zip(w_a, w_b):
            np.testing.assert_array_equal(a, b, "trained weights differ between two runs")


class Killed(BaseException):
    """Stands in for the process dying (Colab disconnect, preempted VM): not an Exception,
    so nothing in the code under test can catch it."""


class TestInterruptedRuns(unittest.TestCase):
    """REGRESSION (PR #14 review): a run killed while it writes its files must still resume,
    without a duplicated or mangled epoch in metrics.csv."""

    def _run_then_kill_during_epoch_2(self, run_dir, kill_patch):
        config = TrainConfig.load(SMOKE)  # 2 epochs: 0, 1
        quiet = lambda *_: None  # noqa: E731
        train(config, run_dir, log=quiet)
        longer = TrainConfig.load(os.path.join(run_dir, "config.json"), epochs=3)
        with kill_patch, self.assertRaises(Killed):
            train(longer, run_dir, resume=True, log=quiet)
        return longer, quiet

    def _assert_resumes_cleanly(self, run_dir, longer, quiet):
        train(longer, run_dir, resume=True, log=quiet)
        self.assertEqual(json.load(open(os.path.join(run_dir, "state.json")))["epoch"], 2)
        with open(os.path.join(run_dir, "metrics.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["epoch"] for r in rows], ["0", "1", "2"])
        for r in rows:  # DictReader files surplus fields under None and fills missing ones with None
            self.assertNotIn(None, r, f"mangled row: {r}")
            self.assertNotIn(None, r.values(), f"mangled row: {r}")
            float(r["seconds"])

    def test_killed_while_writing_state(self):
        real_dump = json.dump

        def dump(obj, *args, **kwargs):
            if isinstance(obj, dict) and "progress_signal" in obj:
                raise Killed
            return real_dump(obj, *args, **kwargs)

        with tempfile.TemporaryDirectory() as run_dir:
            longer, quiet = self._run_then_kill_during_epoch_2(run_dir, mock.patch("json.dump", dump))
            self.assertEqual(json.load(open(os.path.join(run_dir, "state.json")))["epoch"], 1)
            self._assert_resumes_cleanly(run_dir, longer, quiet)

    def test_killed_while_saving_weights(self):
        def save_weights(model, filepath, *args, **kwargs):
            with open(filepath, "wb") as f:
                f.write(b"half a file")
            raise Killed

        with tempfile.TemporaryDirectory() as run_dir:
            longer, quiet = self._run_then_kill_during_epoch_2(
                run_dir, mock.patch.object(tf.keras.Model, "save_weights", save_weights))
            self._assert_resumes_cleanly(run_dir, longer, quiet)

    def test_killed_while_appending_metrics(self):
        with tempfile.TemporaryDirectory() as run_dir:
            config = TrainConfig.load(SMOKE)
            quiet = lambda *_: None  # noqa: E731
            train(config, run_dir, log=quiet)
            with open(os.path.join(run_dir, "metrics.csv"), "a") as f:
                f.write("2,0.97")  # the process died mid-row: no newline, most fields missing
            longer = TrainConfig.load(os.path.join(run_dir, "config.json"), epochs=3)
            self._assert_resumes_cleanly(run_dir, longer, quiet)

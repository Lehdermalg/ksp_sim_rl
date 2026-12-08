"""The actor-critic network, its losses, and the training entry points. Needs TensorFlow
(`pip install -e ".[rl]"`); skipped without it."""

import json
import os
import tempfile
import unittest

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from ksp_sim.controls import gaussian_log_prob_np  # noqa: E402
from ksp_sim.environment import Environment  # noqa: E402
from ksp_sim.rl import model as rl_model  # noqa: E402
from ksp_sim.rl.config import TrainConfig  # noqa: E402
from ksp_sim.rl.evaluate import evaluate  # noqa: E402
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

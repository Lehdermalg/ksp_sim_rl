"""Episode environment."""

import unittest

import numpy as np

from ksp_sim.environment import Environment, exploration_sigma, start_velocity_factor
from tests.helpers import StubPolicy


class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.tiny_model = StubPolicy()

    def test_observation_shape_is_constant(self):
        env = Environment(model=self.tiny_model, max_steps=5, dt=1.0, seed=1)
        self.assertEqual(env.obs.shape, (Environment.OBS_DIM,))
        env.ship.crash()
        env.calculate_current_observations()
        self.assertEqual(env.obs.shape, (Environment.OBS_DIM,), "crashed branch changed the obs length")

    def test_observations_are_finite_and_bounded(self):
        env = Environment(model=self.tiny_model, max_steps=40, dt=1.0, seed=2)
        env.simulate_flight()
        obs = np.array(env.episode_observations)
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertLess(float(np.max(np.abs(obs))), 10.0)

    def test_buffers_stay_aligned(self):
        env = Environment(model=self.tiny_model, max_steps=40, dt=1.0, seed=3)
        env.simulate_flight()
        n = len(env.episode_rewards)
        self.assertEqual(len(env.episode_observations), n)
        self.assertEqual(len(env.episode_actions), n)
        self.assertEqual(len(env.episode_log_probs), n)
        self.assertGreater(n, 0)

    def test_rewards_are_finite(self):
        env = Environment(model=self.tiny_model, max_steps=60, dt=1.0, seed=4)
        env.simulate_flight()
        self.assertTrue(all(np.isfinite(r) for r in env.episode_rewards))

    def test_values_are_recorded_and_aligned(self):
        env = Environment(model=self.tiny_model, max_steps=40, dt=1.0, seed=5)
        env.simulate_flight()
        self.assertEqual(len(env.episode_values), len(env.episode_rewards))
        self.assertTrue(all(np.isfinite(v) for v in env.episode_values))
        self.assertIsNotNone(env.final_obs)
        self.assertEqual(env.final_obs.shape, (Environment.OBS_DIM,))

    def test_crash_is_terminal_not_truncation(self):
        # engines off and no orbital velocity: it can only fall
        env = Environment(model=self.tiny_model, reinforcement_learning=False,
                          max_steps=2000, dt=1.0, seed=6)
        env.ship.velocity_mps = np.array([0.0, 0.0])
        env.simulate_flight()
        self.assertEqual(env.terminated_reason, "crashed")
        self.assertFalse(env.bootstrap)

    def test_escape_is_terminal_not_truncation(self):
        """REGRESSION (#31): an escape was treated as truncation and bootstrapped from the
        critic. Past 10x the target altitude the orbital reward is ~0 for good, so the true
        future reward is only W_ALIVE / (1 - gamma) ~ 0.5. A critic that had not seen such
        states valued them at 15-44 (taper runs of #27), which paid the policy to escape."""
        env = Environment(model=self.tiny_model, reinforcement_learning=False,
                          max_steps=2000, dt=1.0, seed=6)
        r = np.linalg.norm(env.ship.position_m)
        v_escape = np.sqrt(2.0 * env.planet.gravitational_parameter / r)
        env.ship.velocity_mps = 1.5 * v_escape * env.ship.position_m / r   # straight up, unbound
        env.simulate_flight()
        self.assertEqual(env.terminated_reason, "escaped")
        self.assertFalse(env.bootstrap)

    def test_timeout_is_truncation(self):
        """The step limit is the only cut-off whose future the critic must supply."""
        env = Environment(model=self.tiny_model, reinforcement_learning=False,
                          max_steps=20, dt=1.0, seed=8)
        env.simulate_flight()
        self.assertEqual(env.terminated_reason, "timeout")
        self.assertTrue(env.bootstrap)

    def test_curriculum_widens_with_performance(self):
        rng = np.random.default_rng(0)
        easy = [start_velocity_factor(0.0, rng) for _ in range(400)]
        hard = [start_velocity_factor(1.0e6, rng) for _ in range(400)]
        self.assertGreater(min(easy), min(hard))
        self.assertGreater(exploration_sigma(0.0), exploration_sigma(1.0e6))

    def test_deterministic_given_a_seed(self):
        a = Environment(model=self.tiny_model, max_steps=25, dt=1.0, seed=7)
        a.simulate_flight()
        b = Environment(model=self.tiny_model, max_steps=25, dt=1.0, seed=7)
        b.simulate_flight()
        np.testing.assert_allclose(a.episode_rewards, b.episode_rewards, rtol=1e-9)


class TestDeterministicEvaluation(unittest.TestCase):
    def test_zero_sigma_acts_on_the_mean_without_nans(self):
        """sigma = 0 is evaluation mode: no sampling, and no log of a zero-width density."""
        policy = StubPolicy(seed=3)
        env = Environment(model=policy, max_steps=30, dt=1.0, seed=11, sigma=0.0)
        env.simulate_flight()
        self.assertTrue(np.all(np.isfinite(env.episode_log_probs)))
        obs = np.array(env.episode_observations, dtype="float32")
        mu, _ = policy(obs)
        np.testing.assert_allclose(np.array(env.episode_actions), np.clip(mu, 0.0, 1.0), atol=1e-6)

"""Returns and advantages (numpy only)."""

import unittest

import numpy as np

from ksp_sim.rl.advantages import compute_gae, discount_and_normalize_rewards, discount_rewards


class TestGAE(unittest.TestCase):
    def test_gae_reduces_to_td_error_at_lambda_zero(self):
        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 0.5, 0.5]
        adv, _ = compute_gae(rewards, values, last_value=0.0, gamma=0.9, lam=0.0)
        expected = [1.0 + 0.9 * 0.5 - 0.5, 2.0 + 0.9 * 0.5 - 0.5, 3.0 + 0.0 - 0.5]
        np.testing.assert_allclose(adv, expected, rtol=1e-12)

    def test_gae_with_perfect_critic_is_zero(self):
        gamma = 0.9
        rewards = [1.0, 1.0, 1.0]
        # exact discounted returns with no bootstrap
        values = [1 + gamma + gamma ** 2, 1 + gamma, 1.0]
        adv, targets = compute_gae(rewards, values, last_value=0.0, gamma=gamma, lam=0.95)
        np.testing.assert_allclose(adv, np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(targets, values, atol=1e-12)

    def test_value_targets_equal_advantage_plus_value(self):
        rng = np.random.default_rng(0)
        rewards, values = rng.normal(size=20), rng.normal(size=20)
        adv, targets = compute_gae(rewards, values, 0.3, 0.99, 0.95)
        np.testing.assert_allclose(targets, adv + values, rtol=1e-12)

    def test_bootstrap_matters_for_truncated_episodes(self):
        rewards, values = [1.0] * 5, [0.0] * 5
        a_terminal, _ = compute_gae(rewards, values, 0.0, 0.99, 0.95)
        a_truncated, _ = compute_gae(rewards, values, 100.0, 0.99, 0.95)
        self.assertGreater(a_truncated[0], a_terminal[0])


class TestDiscounting(unittest.TestCase):
    def test_known_values(self):
        np.testing.assert_allclose(discount_rewards([10.0, 0.0, -50.0], 0.8), [-22.0, -40.0, -50.0])

    def test_normalisation(self):
        out = discount_and_normalize_rewards([[10.0, 0.0, -50.0], [10.0, 20.0]], 0.8)
        flat = np.concatenate(out)
        self.assertAlmostEqual(float(flat.mean()), 0.0, places=9)
        self.assertAlmostEqual(float(flat.std()), 1.0, places=9)

    def test_constant_rewards_carry_no_within_episode_signal(self):
        """Why the v18 reward could not teach anything: with an (almost) constant per-step
        reward every action in an episode gets nearly the same advantage."""
        const = discount_rewards([0.05] * 200, 0.999966)
        self.assertLess(np.std(np.diff(const)) / abs(np.mean(const)), 1e-3)

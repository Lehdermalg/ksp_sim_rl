"""Rollouts: what the update is trained towards at the end of an episode."""

import unittest

import numpy as np

from ksp_sim.environment import Environment
from ksp_sim.rl.rollouts import collect


class FullThrottleUp:
    """Full throttle, no turning, and a critic that says every state is worth V."""

    V = 123.0

    def __call__(self, obs, training: bool = False):
        n = np.asarray(obs).shape[0]
        return np.tile([1.0, 0.5], (n, 1)), np.full((n, 1), self.V)


class TestEpisodeEnd(unittest.TestCase):
    def test_escape_is_not_bootstrapped(self):
        """REGRESSION (#31): an escaped episode's last value target included gamma * V(final
        state), here ~122. Its future reward is ~0.5, so the target must be the last reward
        alone: below W_ORBITAL + W_FUEL + W_ALIVE."""
        batch, stats = collect(FullThrottleUp(), n_episodes=1, max_steps=1200, dt=1.0, epoch=0,
                               progress_signal=1.0e6, base_seed=5)
        self.assertEqual(stats["outcomes"], {"escaped": 1})
        cap = Environment.W_ORBITAL + Environment.W_FUEL + Environment.W_ALIVE
        self.assertLess(float(batch["value_targets"][-1]), cap)

    def test_timeout_is_bootstrapped(self):
        """A step-limit cut-off still takes its future from the critic."""
        batch, stats = collect(FullThrottleUp(), n_episodes=1, max_steps=10, dt=1.0, epoch=0,
                               progress_signal=1.0e6, base_seed=5)
        self.assertEqual(stats["outcomes"], {"timeout": 1})
        self.assertGreater(float(batch["value_targets"][-1]), 0.9 * FullThrottleUp.V)


if __name__ == "__main__":
    unittest.main()

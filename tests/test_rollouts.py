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


class TestSigmaFloor(unittest.TestCase):
    """`sigma_lo` sets the exploration noise once the curriculum is complete (FINDINGS C1 link
    5: at 0.03 the throttle dead-zones leave no gradient). Its default keeps the schedule as it
    was, so a run that does not set it trains exactly as before."""

    def test_default_schedule_is_unchanged(self):
        _, stats = collect(FullThrottleUp(), n_episodes=1, max_steps=5, dt=1.0, epoch=0,
                           progress_signal=1.0e6, base_seed=5)
        self.assertAlmostEqual(stats["sigma"], 0.03)
        _, stats = collect(FullThrottleUp(), n_episodes=1, max_steps=5, dt=1.0, epoch=0,
                           progress_signal=0.0, base_seed=5)
        self.assertAlmostEqual(stats["sigma"], 0.12)

    def test_floor_is_where_the_noise_ends(self):
        _, stats = collect(FullThrottleUp(), n_episodes=1, max_steps=5, dt=1.0, epoch=0,
                           progress_signal=1.0e6, base_seed=5, sigma_lo=0.06)
        self.assertAlmostEqual(stats["sigma"], 0.06)
        _, stats = collect(FullThrottleUp(), n_episodes=1, max_steps=5, dt=1.0, epoch=0,
                           progress_signal=0.0, base_seed=5, sigma_lo=0.06)
        self.assertAlmostEqual(stats["sigma"], 0.12, msg="the start of the schedule stays")

    def test_explicit_sigma_still_overrides(self):
        """Evaluation passes sigma = 0; the floor must not reach it."""
        env = Environment(model=FullThrottleUp(), max_steps=5, dt=1.0, seed=5, sigma=0.0, sigma_lo=0.06)
        self.assertEqual(env.sigma, 0.0)

    def test_config_carries_it(self):
        from ksp_sim.rl.config import TrainConfig

        self.assertEqual(TrainConfig().sigma_lo, 0.03)
        self.assertEqual(TrainConfig.load("configs/circularise.toml").sigma_lo, 0.03)
        self.assertEqual(TrainConfig.load("configs/circularise.toml", sigma_lo=0.06).sigma_lo, 0.06)


if __name__ == "__main__":
    unittest.main()

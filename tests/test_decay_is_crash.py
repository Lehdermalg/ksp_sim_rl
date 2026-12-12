"""`decay_is_crash`: an episode that runs out of steps on an orbit that is not stable ends as a
crash would, with the crash penalty and no bootstrap (#28, FINDINGS C1 link 10)."""

import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

from ksp_sim.environment import Environment
from ksp_sim.rl import train as train_module
from ksp_sim.rl.config import TrainConfig
from ksp_sim.rl.rollouts import collect
from tests.helpers import TARGET_ALT


class EngineOff:
    """Throttle in its off dead-zone, no turning, and a critic that says every state is worth V."""

    V = 123.0

    def __call__(self, obs, training: bool = False):
        n = np.asarray(obs).shape[0]
        return np.tile([0.0, 0.5], (n, 1)), np.full((n, 1), self.V)


def run(start_alt_m, other_apsis_alt_m=None, decay_is_crash=True, max_steps=10):
    return collect(EngineOff(), n_episodes=1, max_steps=max_steps, dt=1.0, epoch=0, progress_signal=0.0,
                   base_seed=5, sigma=0.0, start_alt_m=start_alt_m, start_other_apsis_alt_m=other_apsis_alt_m,
                   decay_is_crash=decay_is_crash)


class TestDecayIsCrash(unittest.TestCase):
    def test_grazing_coast_ends_as_decaying_without_bootstrap(self):
        batch, stats = run(TARGET_ALT, 0.0)
        self.assertEqual(stats["outcomes"], {"decaying": 1})
        # last value target = last reward alone: at most W_ORBITAL + W_FUEL + W_ALIVE + CRASH_PENALTY
        cap = Environment.W_ORBITAL + Environment.W_FUEL + Environment.W_ALIVE + Environment.CRASH_PENALTY
        self.assertLess(float(batch["value_targets"][-1]), cap + 1e-9)

    def test_off_by_default_the_same_coast_is_a_bootstrapped_timeout(self):
        batch, stats = run(TARGET_ALT, 0.0, decay_is_crash=False)
        self.assertEqual(stats["outcomes"], {"timeout": 1})
        self.assertGreater(float(batch["value_targets"][-1]), 0.9 * EngineOff.V)

    def test_stable_orbit_is_still_a_bootstrapped_timeout(self):
        batch, stats = run(TARGET_ALT)
        self.assertEqual(stats["outcomes"], {"timeout": 1})
        self.assertGreater(float(batch["value_targets"][-1]), 0.9 * EngineOff.V)

    def test_the_line_is_the_top_of_the_atmosphere(self):
        """69 km circular survives >100 orbits in this simulator, but it is not stable by
        Gate 0a's definition, and that definition is what the check enforces."""
        self.assertEqual(run(69.0e3)[1]["outcomes"], {"decaying": 1})
        self.assertEqual(run(71.0e3)[1]["outcomes"], {"timeout": 1})

    def test_penalty_is_added_once_to_the_last_step(self):
        for flag in (False, True):
            env = Environment(model=EngineOff(), reinforcement_learning=True, dt=1.0, max_steps=10, sigma=0.0,
                              seed=5, start_alt_m=TARGET_ALT, start_other_apsis_alt_m=0.0, decay_is_crash=flag)
            env.simulate_flight()
            if flag:
                with_penalty = env.episode_rewards
            else:
                without = env.episode_rewards
        np.testing.assert_array_equal(with_penalty[:-1], without[:-1])
        self.assertAlmostEqual(with_penalty[-1] - without[-1], Environment.CRASH_PENALTY)


class TestConfig(unittest.TestCase):
    def test_default_is_off(self):
        self.assertFalse(TrainConfig().decay_is_crash)

    def test_cli_flag_turns_it_on(self):
        for argv, expected in ((["--decay-is-crash"], True), ([], False)):
            with mock.patch.object(train_module, "train") as fake:
                train_module.main(["--config", "configs/grazing.toml", "--run-dir", "unused", *argv])
            self.assertIs(fake.call_args[0][0].decay_is_crash, expected)

    @pytest.mark.tf  # train() imports TensorFlow; CI runs this in the rl job
    def test_training_passes_it_to_collect(self):
        config = TrainConfig.load("configs/grazing.toml", epochs=1, decay_is_crash=True)
        captured = {}

        def fake_collect(*args, **kwargs):
            captured.update(kwargs)
            raise StopIteration

        with tempfile.TemporaryDirectory() as run_dir, \
                mock.patch.object(train_module, "collect", side_effect=fake_collect):
            with self.assertRaises(StopIteration):
                train_module.train(config, run_dir, log=lambda line: None)
        self.assertIs(captured["decay_is_crash"], True)


if __name__ == "__main__":
    unittest.main()

"""Action space and log-probabilities."""

import math
import unittest

import numpy as np

from ksp_sim.controls import THROTTLE_DEADZONE, action_to_controls, controls_to_action, gaussian_log_prob_np, sample_action
from ksp_sim.mathutil import normalize
from tests.helpers import KERBIN, make_ship


class TestActionSpace(unittest.TestCase):
    def test_throttle_endpoints(self):
        self.assertAlmostEqual(action_to_controls([0.0, 0.5])[0], 0.0)
        self.assertAlmostEqual(action_to_controls([1.0, 0.5])[0], 100.0)
        self.assertAlmostEqual(action_to_controls([0.5, 0.5])[0], 50.0)

    def test_throttle_deadzone_is_reachable_inside_the_sigmoid(self):
        """A sigmoid cannot output exactly 0 or 1, so the off/full commands must sit strictly
        inside the range or the optimum is unreachable and the gradient dies there."""
        self.assertAlmostEqual(action_to_controls([THROTTLE_DEADZONE, 0.5])[0], 0.0)
        self.assertAlmostEqual(action_to_controls([1.0 - THROTTLE_DEADZONE, 0.5])[0], 100.0)
        self.assertAlmostEqual(action_to_controls([0.05, 0.5])[0], 0.0)
        self.assertGreater(THROTTLE_DEADZONE, 0.0)

    def test_pitch_rate_endpoints(self):
        self.assertAlmostEqual(action_to_controls([0.5, 0.5])[1], 0.0)   # hold attitude
        self.assertAlmostEqual(action_to_controls([0.5, 1.0])[1], 1.0)   # full rate one way
        self.assertAlmostEqual(action_to_controls([0.5, 0.0])[1], -1.0)  # full rate the other

    def test_pitch_rate_reaches_prograde_within_the_episode(self):
        """REGRESSION (v18): +-0.01 deg/step needed 9000 steps to reach prograde against a
        5000-step cap. At 5 deg/s and dt=1 the same turn takes about 18."""
        ship = make_ship()
        steps = 0
        while steps < 60:
            ship.command_pitch_rate(1.0, dt=1.0)
            steps += 1
            if float(np.dot(ship.thrust_versor(KERBIN), normalize(ship.velocity_mps))) > 0.99:
                break
        self.assertLess(steps, 30, "cannot point prograde in a useful number of steps")

    def test_pitch_rate_scales_with_dt(self):
        """v18's delta was per-STEP, so the achievable turn depended on the integrator."""
        # absurd reaction-wheel torque so the rate saturates immediately and the test
        # isolates the dt scaling rather than the ramp-up transient
        slow = make_ship(reaction_wheel_torque_nm=1.0e14)
        fast = make_ship(reaction_wheel_torque_nm=1.0e14)
        for _ in range(10):
            slow.command_pitch_rate(1.0, dt=0.5)
        for _ in range(5):
            fast.command_pitch_rate(1.0, dt=1.0)
        self.assertAlmostEqual(slow.thrust_angle, fast.thrust_angle, delta=math.radians(0.01))

    def test_attitude_has_inertia(self):
        """A 400 t stack cannot reverse its rotation in one step."""
        ship = make_ship()
        for _ in range(10):
            ship.command_pitch_rate(1.0, dt=1.0)
        spun_up = ship.pitch_rate_radps
        self.assertGreater(spun_up, 0.0)
        ship.command_pitch_rate(-1.0, dt=1.0)
        self.assertGreater(ship.pitch_rate_radps, -spun_up)

    def test_pitch_rate_is_capped(self):
        ship = make_ship()
        for _ in range(200):
            ship.command_pitch_rate(5.0, dt=1.0)  # over-driven demand
        self.assertLessEqual(ship.pitch_rate_radps, ship.max_pitch_rate_radps + 1e-9)

    def test_thrust_angle_stays_wrapped(self):
        ship = make_ship()
        for _ in range(500):
            ship.command_pitch_rate(1.0, dt=1.0)
            self.assertLessEqual(abs(ship.thrust_angle), math.pi + 1e-9)

    def test_round_trip(self):
        for throttle in [0.0, 17.3, 50.0, 100.0]:
            for rate in [-1.0, -0.4, 0.0, 0.25, 1.0]:
                t2, r2 = action_to_controls(controls_to_action(throttle, rate))
                self.assertAlmostEqual(t2, throttle, places=9)
                self.assertAlmostEqual(r2, rate, places=9)

    def test_sampling_stays_in_the_box(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            a = sample_action(np.array([0.02, 0.98]), 0.3, rng)
            self.assertTrue(np.all(a >= 0.0) and np.all(a <= 1.0))


class TestLogProb(unittest.TestCase):
    def test_matches_analytic_normal(self):
        mu, sigma, x = 0.4, 0.25, 0.6
        expected = -math.log(sigma * math.sqrt(2 * math.pi)) - 0.5 * ((x - mu) / sigma) ** 2
        self.assertAlmostEqual(float(gaussian_log_prob_np(mu, sigma, x)), expected, places=12)

    def test_peaks_at_the_mean(self):
        mu, sigma = 0.5, 0.2
        self.assertGreater(gaussian_log_prob_np(mu, sigma, mu), gaussian_log_prob_np(mu, sigma, mu + 0.1))

    def test_log_prob_magnitude_is_sane(self):
        """REGRESSION (v18): the stored action was the 0-100 throttle while mu was a sigmoid
        output, giving log-probs of ~-3e5 and a policy loss of 207812."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            mu = rng.uniform(0.0, 1.0, size=2)
            action = sample_action(mu, 0.2, rng)
            lp = float(np.sum(gaussian_log_prob_np(mu, 0.2, action)))
            self.assertLess(abs(lp), 50.0, f"log_prob={lp} for mu={mu}, action={action}")

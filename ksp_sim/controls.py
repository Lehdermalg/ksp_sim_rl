"""Action space: what the agent commands and how it maps onto the vehicle.

The agent emits two numbers in (0, 1). Both are rates, not setpoints: a throttle setting
(with a dead-zone at each end so "off" and "full" are reachable inside a sigmoid) and a
normalised pitch-rate demand. The vehicle turns through its own angular dynamics.
"""

import math

import numpy as np

THROTTLE_MIN, THROTTLE_MAX = 0.0, 100.0
THROTTLE_DEADZONE = 0.1  # u <= 0.1 -> engines off, u >= 0.9 -> full


def action_to_controls(action):
    """action in (0,1)^2  ->  (throttle [0,100], normalised pitch-rate demand [-1, +1])."""
    a = np.clip(np.asarray(action, dtype=float).reshape(-1), 0.0, 1.0)
    span = 1.0 - 2.0 * THROTTLE_DEADZONE
    frac = np.clip((a[0] - THROTTLE_DEADZONE) / span, 0.0, 1.0)
    throttle = THROTTLE_MIN + (THROTTLE_MAX - THROTTLE_MIN) * frac
    pitch_rate = 2.0 * a[1] - 1.0  # normalised turn-rate demand in [-1, +1]
    return float(throttle), float(pitch_rate)


def controls_to_action(throttle: float, pitch_rate: float):
    """Inverse of `action_to_controls`, handy for scripted baselines and for tests."""
    span = 1.0 - 2.0 * THROTTLE_DEADZONE
    u0 = THROTTLE_DEADZONE + span * (throttle - THROTTLE_MIN) / (THROTTLE_MAX - THROTTLE_MIN)
    u1 = 0.5 * (float(np.clip(pitch_rate, -1.0, 1.0)) + 1.0)
    return np.clip(np.array([u0, u1], dtype=float), 0.0, 1.0)


def gaussian_log_prob_np(mu, sigma, action):
    """Element-wise Gaussian log density (numpy mirror of the TF version)."""
    mu = np.asarray(mu, dtype=float)
    action = np.asarray(action, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return -0.5 * ((action - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def sample_action(mu, sigma, rng):
    """Sample and clip into the valid action box.

    Clipping makes the density slightly incorrect at the boundaries; that is the usual
    trade-off for a bounded Gaussian policy and is fine at these sigmas. Swap in a Beta or a
    squashed Gaussian if you want it exact.
    """
    mu = np.asarray(mu, dtype=float).reshape(-1)
    return np.clip(mu + sigma * rng.standard_normal(mu.shape), 0.0, 1.0)

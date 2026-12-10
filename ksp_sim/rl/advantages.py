"""Returns and advantages. Pure numpy, no deep-learning framework."""

import numpy as np


def compute_gae(rewards, values, last_value, gamma: float, lam: float):
    """Generalised advantage estimation.

    `last_value` is V(s_T) for an episode cut off by the step limit and 0.0 for a terminal one:
    a crash or an escape really is the end (#31), a truncated episode is not. Returns `(advantages, value_targets)`.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float64)
    gae = 0.0
    for t in range(T - 1, -1, -1):
        next_value = values[t + 1] if t + 1 < T else float(last_value)
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    return advantages, advantages + values


def discount_rewards(rewards, discount_factor: float):
    discounted = np.asarray(rewards, dtype=np.float64).copy()
    for step in range(len(discounted) - 2, -1, -1):
        discounted[step] += discounted[step + 1] * discount_factor
    return discounted


def discount_and_normalize_rewards(all_rewards, discount_factor: float):
    """Whole-episode returns, normalised across a batch. The REINFORCE advantage."""
    all_discounted = [discount_rewards(r, discount_factor) for r in all_rewards]
    flat = np.concatenate(all_discounted)
    mean, std = float(flat.mean()), float(flat.std())
    if std < 1e-8:
        std = 1.0
    return [(d - mean) / std for d in all_discounted]

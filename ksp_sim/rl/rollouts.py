"""Collect a batch of episodes with the current policy. No deep-learning framework here: the
model is any callable `obs -> (mu, value)`."""

import numpy as np

from ksp_sim.environment import Environment
from ksp_sim.rl.advantages import compute_gae


def collect(
    model,
    n_episodes: int,
    max_steps: int,
    dt: float,
    epoch: int,
    progress_signal: float,
    discount_factor: float = 0.99,
    gae_lambda: float = 0.95,
    base_seed: int = 0,
    sigma: float = None,
    sigma_lo: float = 0.03,
    start_alt_m: float = None,
    start_other_apsis_alt_m: float = None,
    reward_k_scale: float = 1.0,
    decay_is_crash: bool = False,
    atmosphere_reward: str = "none",
    verbose: bool = False,
):
    """Run `n_episodes`, return `(batch, stats)`.

    `batch` holds flat arrays for the update: observations, actions, old log-probs,
    normalised advantages and value targets. `stats` summarises the epoch; its
    `mean_step_reward` is the curriculum signal, since reward per step is comparable across
    episode lengths and the return is not.

    Seeds are `base_seed + 1000 * epoch + episode`, so a run is reproducible from its seed.
    """
    obs_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], []
    returns, step_returns, lengths, outcomes = [], [], [], []
    env = None

    for episode in range(n_episodes):
        env = Environment(
            model=model,
            reinforcement_learning=True,
            going_to_orbit=False,
            dt=dt,
            max_steps=max_steps,
            progress_signal=progress_signal,
            sigma=sigma,
            sigma_lo=sigma_lo,
            start_alt_m=start_alt_m,
            start_other_apsis_alt_m=start_other_apsis_alt_m,
            reward_k_scale=reward_k_scale,
            decay_is_crash=decay_is_crash,
            atmosphere_reward=atmosphere_reward,
            seed=base_seed + 1000 * epoch + episode,
            epoch=epoch,
            episode=episode,
        )
        env.simulate_flight(verbose=verbose)

        last_value = env.policy_forward(env.final_obs)[1] if env.bootstrap else 0.0
        advantages, value_targets = compute_gae(
            env.episode_rewards, env.episode_values, last_value, discount_factor, gae_lambda
        )

        obs_b.append(np.asarray(env.episode_observations, dtype=np.float32))
        act_b.append(np.asarray(env.episode_actions, dtype=np.float32))
        logp_b.append(np.asarray(env.episode_log_probs, dtype=np.float32))
        adv_b.append(advantages.astype(np.float32))
        ret_b.append(value_targets.astype(np.float32))

        n = max(len(env.episode_rewards), 1)
        returns.append(env.episode_cumulated_rewards)
        step_returns.append(env.episode_cumulated_rewards / n)
        lengths.append(n)
        outcomes.append(env.terminated_reason)

    advantages = np.concatenate(adv_b)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    batch = {
        "obs": np.concatenate(obs_b),
        "actions": np.concatenate(act_b),
        "log_probs": np.concatenate(logp_b),
        "advantages": advantages.astype(np.float32),
        "value_targets": np.concatenate(ret_b),
    }
    stats = {
        "mean_return": float(np.mean(returns)),
        "max_return": float(np.max(returns)),
        "mean_step_reward": float(np.mean(step_returns)),
        "best_step_reward": float(np.max(step_returns)),
        "mean_length": float(np.mean(lengths)),
        "sigma": float(env.sigma) if env is not None else float("nan"),
        "env_steps": int(sum(lengths)),
        "outcomes": {k: outcomes.count(k) for k in sorted(set(outcomes), key=str)},
    }
    return batch, stats

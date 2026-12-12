"""The actor-critic network and its losses. The only module that imports TensorFlow."""

import numpy as np
import tensorflow as tf

from ksp_sim.environment import Environment


def build_model(obs_dim: int = Environment.OBS_DIM, hidden: int = 64, layers: int = 2,
                action_dim: int = 2) -> tf.keras.Model:
    """Shared trunk, two heads: the action mean in (0, 1) and a state-value estimate.

    `action_dim` is 2 for the pilot (throttle, pitch rate) and 3 for the helmsman (#59).

    The critic is what makes per-step credit assignment possible. Without it the advantage is
    the whole-episode normalised return, so every action inside a good episode looks equally
    good and the policy has almost nothing to climb.
    """
    inputs = tf.keras.Input(shape=(obs_dim,))
    x = inputs
    for _ in range(layers):
        x = tf.keras.layers.Dense(hidden, activation="tanh")(x)
    # small init on the head keeps the sigmoid near 0.5 at start, where the gradient lives
    mu = tf.keras.layers.Dense(
        action_dim, activation="sigmoid", kernel_initializer=tf.keras.initializers.RandomNormal(stddev=0.01), name="policy"
    )(x)
    value = tf.keras.layers.Dense(1, name="value")(x)
    return tf.keras.Model(inputs=inputs, outputs=[mu, value])


def gaussian_log_prob_tf(mu, sigma, action):
    sigma = tf.cast(sigma, tf.float32)
    return -0.5 * ((action - mu) / sigma) ** 2 - tf.math.log(sigma) - 0.5 * tf.math.log(2.0 * np.pi)


def losses(model, obs, actions, old_log_probs, advantages, value_targets, sigma,
           algo: str = "ppo", clip: float = 0.2):
    """`(policy_loss, value_loss)` for one mini-batch. `algo="reinforce"` drops the clipping
    and the ratio, leaving a plain policy gradient: one pass per epoch, no trust region. Fed
    the GAE advantages training computes, that is a policy gradient with a learned baseline
    (actor-critic), not vanilla REINFORCE on whole-episode returns."""
    mu, value = model(obs, training=True)
    log_probs = tf.reduce_sum(gaussian_log_prob_tf(mu, sigma, actions), axis=1)
    if algo == "ppo":
        ratio = tf.exp(log_probs - old_log_probs)
        clipped = tf.clip_by_value(ratio, 1.0 - clip, 1.0 + clip)
        policy_loss = -tf.reduce_mean(tf.minimum(ratio * advantages, clipped * advantages))
    elif algo == "reinforce":
        policy_loss = -tf.reduce_mean(log_probs * advantages)
    else:
        raise ValueError(f"unknown algo {algo!r}")
    value_loss = tf.reduce_mean(tf.square(tf.squeeze(value, axis=1) - value_targets))
    return policy_loss, value_loss

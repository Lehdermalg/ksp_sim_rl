"""Shared fixtures for the test suite: the reference planet, a standard vehicle, and a tiny
policy that needs no deep-learning framework."""

from copy import deepcopy

import numpy as np

from ksp_sim.environment import Environment
from ksp_sim.parts import engine_boar, ft_Jumbo_64, ft_x200_32
from ksp_sim.planet import Planets
from ksp_sim.rocket import Rocket

KERBIN = Planets.Kerbin.value
MU = KERBIN.gravitational_parameter
R_K = KERBIN.radius_m
TARGET_ALT = 75.0e3


def make_ship(alt_m=TARGET_ALT, v_factor=1.0, n_boar=3, n_jumbo=6, n_x200=3,
              max_pitch_rate_dps=5.0, reaction_wheel_torque_nm=100.0e3):
    """The mission vehicle at `alt_m`, moving tangentially at `v_factor` x circular velocity."""
    parts = [deepcopy(engine_boar) for _ in range(n_boar)]
    cross = list(parts)
    parts += [deepcopy(ft_Jumbo_64) for _ in range(n_jumbo)]
    parts += [deepcopy(ft_x200_32) for _ in range(n_x200)]
    r = R_K + alt_m
    v = KERBIN.orbital_velocity_mps(altitude_m=alt_m) * v_factor
    return Rocket(
        mass_kg=10.0e3, cross_section_list=cross, part_list=parts,
        position_m=np.array([r, 0.0]), velocity_mps=np.array([0.0, v]),
        acceleration_mps2=np.array([0.0, 0.0]), planet=KERBIN,
        max_pitch_rate_dps=max_pitch_rate_dps, reaction_wheel_torque_nm=reaction_wheel_torque_nm,
    )


class StubPolicy:
    """A fixed random two-layer network in numpy, with the same interface the environment
    expects from a real model: a (batch, OBS_DIM) array in, `(mu, value)` out, `mu` in (0, 1).

    The environment is model-agnostic, so its tests must not need TensorFlow.
    """

    def __init__(self, seed: int = 0, hidden: int = 16):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(scale=0.3, size=(Environment.OBS_DIM, hidden))
        self.w_mu = rng.normal(scale=0.3, size=(hidden, 2))
        self.w_v = rng.normal(scale=0.3, size=(hidden, 1))

    def __call__(self, obs, training: bool = False):
        h = np.tanh(np.asarray(obs, dtype=float) @ self.w1)
        mu = 1.0 / (1.0 + np.exp(-(h @ self.w_mu)))
        return mu, h @ self.w_v

"""Reward shaping."""

import math

import numpy as np

def orbital_reward(
    r_apoapsis: float,
    r_periapsis: float,
    planet_radius_m: float,
    target_alt_m: float,
    circularity_k: float = 20.0,
    proximity_k: float = 10.0,
) -> float:
    if not (np.isfinite(r_apoapsis) and np.isfinite(r_periapsis)):
        return 0.0
    ra, rp = float(r_apoapsis), float(r_periapsis)
    if ra <= 0.0 or rp < 0.0 or ra < rp:
        return 0.0

    a = 0.5 * (ra + rp)
    e = (ra - rp) / (ra + rp)
    if e >= 1.0:
        return 0.0

    a_target = planet_radius_m + target_alt_m
    alt_error = (a - a_target) / a_target

    reward = math.exp(-circularity_k * e * e) * math.exp(-proximity_k * alt_error * alt_error)

    if rp < planet_radius_m:  # sub-orbital: continuous taper to 0 at the planet centre
        reward *= (max(rp, 0.0) / planet_radius_m) ** 3

    return float(reward)

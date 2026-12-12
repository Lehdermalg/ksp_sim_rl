"""Reward shaping."""

import math

import numpy as np

# How the reward treats a periapsis inside the atmosphere (#28, FINDINGS C1 link 11):
#   "none"  - as before: only a sub-orbital periapsis is tapered;
#   "gate"  - the reward is 0 while the periapsis is below the top of the atmosphere;
#   "taper" - #27's linear taper, from 1 at the top of the atmosphere to ATMOSPHERE_FLOOR at
#             the surface, and the sub-orbital cubic taper continuing from that floor.
ATMOSPHERE_MODES = ("none", "gate", "taper")
ATMOSPHERE_FLOOR = 0.5


def orbital_reward(
    r_apoapsis: float,
    r_periapsis: float,
    planet_radius_m: float,
    target_alt_m: float,
    circularity_k: float = 20.0,
    proximity_k: float = 10.0,
    k_scale: float = 1.0,
    atmosphere: str = "none",
    atmosphere_m: float = 0.0,
) -> float:
    """Circularity times proximity, each a Gaussian; a sub-orbital trajectory is tapered.

    `k_scale` multiplies both `circularity_k` and `proximity_k`, so it narrows the reward
    without changing its shape: the 1/e width falls as 1/sqrt(k_scale). At 1 the width in
    semi-major axis is ~213 km at 75 km; 10 gives ~67 km and 100 gives ~21 km (#28).

    `atmosphere` ("none", "gate" or "taper", see ATMOSPHERE_MODES) says how a periapsis below
    `atmosphere_m` altitude is treated. Such an orbit decays from drag. "none" gives the reward
    as it was before.
    """
    if atmosphere not in ATMOSPHERE_MODES:
        raise ValueError(f"atmosphere must be one of {ATMOSPHERE_MODES}, not {atmosphere!r}")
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

    reward = (math.exp(-k_scale * circularity_k * e * e)
              * math.exp(-k_scale * proximity_k * alt_error * alt_error))

    in_atmosphere = rp < planet_radius_m + atmosphere_m
    if atmosphere == "gate" and in_atmosphere:
        return 0.0

    floor = ATMOSPHERE_FLOOR if atmosphere == "taper" and atmosphere_m > 0.0 else 1.0
    if rp < planet_radius_m:  # sub-orbital: continuous taper to 0 at the planet centre
        reward *= floor * (max(rp, 0.0) / planet_radius_m) ** 3
    elif atmosphere == "taper" and in_atmosphere:  # linear, 1 at the top to the floor at the surface
        reward *= floor + (1.0 - floor) * (rp - planet_radius_m) / atmosphere_m

    return float(reward)

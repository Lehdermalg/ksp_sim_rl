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
    atmosphere_m: float = 0.0,
    atmosphere_floor: float = 0.5,
) -> float:
    """Reward in [0, 1] for the orbit (ra, rp): 1 for a circular orbit at the target altitude.

    A periapsis inside the atmosphere (below `atmosphere_m`) is tapered linearly, from 1 at the
    top of the atmosphere to `atmosphere_floor` at the surface. Such an orbit decays from drag
    unless the engine keeps propping it up, which is not a payload in orbit. Without the taper,
    trained policies parked with the periapsis at 46-49 km and scored 0.89-0.99 (#16).

    Below the surface the existing cubic taper continues from that floor, so the reward stays
    continuous and keeps rising with periapsis all the way from the hardest start (about 280 km
    below the surface). A taper that reached zero at the surface would erase that signal.
    `atmosphere_m = 0` gives the reward as it was before #16.
    """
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

    floor = atmosphere_floor if atmosphere_m > 0.0 else 1.0
    if rp < planet_radius_m:  # sub-orbital: continuous taper to 0 at the planet centre
        reward *= floor * (max(rp, 0.0) / planet_radius_m) ** 3
    elif rp < planet_radius_m + atmosphere_m:  # periapsis in the air: the orbit decays
        reward *= floor + (1.0 - floor) * (rp - planet_radius_m) / atmosphere_m

    return float(reward)

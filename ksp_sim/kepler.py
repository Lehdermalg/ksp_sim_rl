"""Exact two-body coasting for bound orbits above the atmosphere (simulator speed, part 2).

Above the atmosphere's cutoff there is no drag and no thrust, so a coast is a Kepler orbit and
can be advanced in one step instead of thousands of integrator steps. `HelmsmanEpisode` uses it
only when asked (`coast="kepler"`). Inside the atmosphere it keeps the velocity-Verlet steps,
so drag is unchanged.

The propagation uses Lagrange's f and g with the change in eccentric anomaly as the unknown
(Battin's form), which stays well conditioned for nearly circular orbits:

    dM = dE + S (1 - cos dE) - C sin dE,   C = 1 - r0/a,  S = (r0 . v0) / sqrt(mu a)

`dt` may span several orbits.
"""

import math

import numpy as np


def _norm(v) -> float:
    return math.sqrt(float(v @ v))


def semi_major_axis_m(r0, v0, mu: float) -> float:
    """inf for a parabolic or hyperbolic trajectory."""
    inv_a = 2.0 / _norm(r0) - float(v0 @ v0) / mu
    return 1.0 / inv_a if inv_a > 0.0 else float("inf")


def propagate(r0, v0, mu: float, dt: float):
    """Position and velocity after coasting `dt` seconds on a bound (elliptic) orbit."""
    r0 = np.asarray(r0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if dt == 0.0:
        return r0.copy(), v0.copy()
    a = semi_major_axis_m(r0, v0, mu)
    if not math.isfinite(a):
        raise ValueError("propagate needs a bound orbit")
    r0n = _norm(r0)
    sqrt_a = math.sqrt(a)
    n = math.sqrt(mu / a ** 3)
    c = 1.0 - r0n / a                                  # e cos E0
    s = float(r0 @ v0) / (math.sqrt(mu) * sqrt_a)       # e sin E0
    dm = n * dt
    de = dm
    for _ in range(50):                                 # Newton; f' = 1 - e cos E > 0
        sin_de, cos_de = math.sin(de), math.cos(de)
        f = de + s * (1.0 - cos_de) - c * sin_de - dm
        step = f / (1.0 + s * sin_de - c * cos_de)
        de -= step
        if abs(step) < 1e-14 * max(1.0, abs(de)):
            break
    sin_de, cos_de = math.sin(de), math.cos(de)
    r = a + (r0n - a) * cos_de + s * a * sin_de
    f_l = 1.0 - a / r0n * (1.0 - cos_de)
    g_l = dt - (de - sin_de) / n
    fdot = -math.sqrt(mu * a) / (r * r0n) * sin_de
    gdot = 1.0 - a / r * (1.0 - cos_de)
    return f_l * r0 + g_l * v0, fdot * r0 + gdot * v0


def mean_anomaly(nu: float, e: float) -> float:
    """Mean anomaly in [0, 2 pi) of true anomaly `nu` on an ellipse of eccentricity `e`."""
    big_e = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0), math.sqrt(1.0 + e) * math.cos(nu / 2.0))
    return (big_e - e * math.sin(big_e)) % (2.0 * math.pi)


def time_between(nu0: float, nu1: float, e: float, a: float, mu: float) -> float:
    """Time to coast forward from true anomaly `nu0` to `nu1`, in [0, one period)."""
    n = math.sqrt(mu / a ** 3)
    return ((mean_anomaly(nu1, e) - mean_anomaly(nu0, e)) % (2.0 * math.pi)) / n


def entry_true_anomaly(r_boundary: float, e: float, a: float) -> float:
    """True anomaly at which the orbit descends through radius `r_boundary` (in (pi, 2 pi)),
    or nan if it never goes below it."""
    p = a * (1.0 - e * e)
    if e <= 0.0 or p / (1.0 + e) >= r_boundary:
        return float("nan")
    cos_nu = (p / r_boundary - 1.0) / e
    if cos_nu >= 1.0:
        return float("nan")
    return 2.0 * math.pi - math.acos(max(-1.0, cos_nu))

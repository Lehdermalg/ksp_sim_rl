"""The helmsman: a coarse agent that orders burns, and an executor that flies them exactly (#59,
FINDINGS C5).

Layers (#59; ROADMAP *Layers the end state needs*):

    captain   = Guidance, manoeuvre level: which orbit to reach (here fixed: the order)
    helmsman  = Guidance -> Control hand-over: which burns, where, how much, which way
    pilot     = Control: throttle and attitude now

This module has no pilot yet. An ordered burn is executed exactly: the vehicle points in the
ordered direction at once, with no rotation, holds that inertial attitude, and burns at full
throttle until the ordered delta-v is delivered (the last step throttled down to hit it). A
pilot flying the same order would have to turn first; this is the idealised version, so the
helmsman gets exactly what it asks for. Coasts between burns, and the burns themselves, use
the simulator's own integrator, drag included.

An episode is at most `decisions_max` decisions (default `DECISIONS_MAX`); the observation
gives the share of them still left. Each decision is three numbers in (0, 1):

    u0  where:  the true anomaly at which to burn, 2 pi u0 (0.5 = apoapsis, 0 or 1 = periapsis).
                The burn starts the next time the vehicle passes that point. On an orbit with
                e < E_MIN (true anomaly undefined) or e >= 1, it starts now.
    u1  how much: u1 <= DV_DEADZONE orders no burn and ends the episode ("done"); above it,
                DV_MAX_MPS * x with x = (u1 - DV_DEADZONE) / (1 - DV_DEADZONE) ("linear"),
                DV_MAX_MPS * x**2 ("squared"), or DV_LOG_D0_MPS * ((1 + DV_MAX_MPS / DV_LOG_D0_MPS)**x - 1)
                ("log"; see DV_ENCODINGS).
    u2  which way: 2 pi (u2 - 0.5) from the velocity vector, positive towards radially out.
                0.5 = prograde, 0 or 1 = retrograde.

With `done_output` (C5, the "done" arm) a decision is four numbers: "done" is its own output
and leaves u1 to the delta-v alone.

    u1  how much: DV_MAX_MPS * x with x = u1 over the whole of [0, 1] (no dead zone), linear or
                squared as above. An order of 0 m/s flies nothing and ends nothing.
    u3  stop: u3 > DONE_THRESHOLD ends the episode before the order is flown.

DONE_THRESHOLD is 0.5 because the untrained policy's sigmoid head starts every output near 0.5:
at sigma 0.05 a threshold more than about 2 sigma from there would never be explored.

With `direction_encoding="vector"` (C5, the direction arm, #99) the direction is a 2-vector
instead of u2 alone, and a decision is four numbers:

    u2, u3  which way: the angle of (u2 - 0.5, u3 - 0.5), atan2(u3 - 0.5, u2 - 0.5), from the
                velocity vector, positive towards radially out: (1, 0.5) is prograde, (0, 0.5)
                retrograde, (0.5, 1) radially out. At exactly (0.5, 0.5) it is prograde.

Why (C5 link 11): with "angle", the untrained policy's u2 sits at 0.49-0.51, so a burn more than
90 degrees from prograde needs |u2 - 0.5| >= 0.25, 5 sigma at sigma 0.05; retrograde was never
sampled and the policies never learned it. With "vector", outputs near (0.5, 0.5) give a
direction near uniform, and no direction needs a sigmoid at its end: a direction is a vector of
any length, and a longer one is a more precise one (angle noise about sigma / length). u0, u1 (and
"done") and the Δv encodings are unchanged. It can't be combined with `done_output`, whose stop
is also u3.

The orbit is judged at `EPISODE_S` (4000 s, as Gate 0a's evaluation): after the last decision
the vehicle coasts there unless its orbit is already stable, which in vacuum it keeps.

With `intents` (C5, the named-intents arm, #107) a decision first names what it is for, and is
ten numbers: the vector action's four, then six scores, one per choice in `INTENTS`. The highest
score picks (the first on a tie):

    free             a burn where u0 says, the way (u2, u3) say, as the vector action.
    raise_apoapsis   prograde at the periapsis: true anomaly 0, along the velocity.
    lower_apoapsis   retrograde at the periapsis: true anomaly 0, against the velocity.
    raise_periapsis  prograde at the apoapsis: true anomaly pi, along the velocity.
    lower_periapsis  retrograde at the apoapsis: true anomaly pi, against the velocity.
    done             the helmsman's own claim that it is finished: nothing is flown and the
                     episode ends.

"Done" is a choice of its own, not a small burn: u1 is the delta-v of every burn over the whole
of [0, 1], DV_MAX_MPS * u1 ("linear"), DV_MAX_MPS * u1**2 ("squared") or the "log" scale, with no dead zone, so
a tiny u1 is a tiny burn. An order of 0 m/s is the limit of one: it coasts to its point like any
order and flies nothing there, so 0 and 1e-6 m/s end at the same time (without intents a 0 m/s
order stays where it is, as before). The owner (2026-12-16): "the helmsman needs to explicitly claim their decisions
are completed"; a near-zero burn is neither "done" nor "do nothing". A named intent ignores u0,
u2 and u3. Where it burns is the named apsis, reached as any order's point is:
- within `NOW_TOL_RAD` of it, the burn starts now (as the scripted helmsman's `_now_or`);
- on an orbit with e < E_MIN (no apsides) or e >= 1 (not bound), it starts now, as any order does;
- otherwise the vehicle coasts there, drag and all, by `coast_to`: a coast that meets the ground
  first ends the episode as a crash, one that meets the 4000 s window first ends it on the
  clock, with nothing flown, and one through the atmosphere can stop where drag turns the
  target behind the vehicle (#109), all just as for a free burn ordered at that point.

The free burn keeps the place and direction of every order the vector action can give, and u1
still reaches every delta-v from 0 to DV_MAX_MPS: an intent narrows nothing the policy could
do before. Why (C5 links 14, 15): a run either finds the retrograde burn that lowers an
apoapsis or never orders retrograde at all; with intents "lower" is one of six discrete choices
from the first epoch, place and direction included. Needs `direction_encoding="vector"`.

With `observe_clock` (C5, the clock arm) the observation has one more number at its end: the
share of that window still left, (episode_s - t) / episode_s, in [0, 1]. Without it the policy
cannot tell an order it has time to fly from one the window will cut off (C5 link 5: seed 1's
misses end on the clock). Off, the observation is exactly as before (`OBS_DIM` numbers).
"""

import math
from dataclasses import dataclass

import numpy as np

from ksp_sim import kepler
from ksp_sim.environment import Environment, is_on_target, is_stable_orbit
from ksp_sim.reward import orbital_reward
from ksp_sim.mathutil import norm2

DECISIONS_MAX = 5  # the default; links 2-4 of C5 ran with it, the decision-cap arm with 10
DV_MAX_MPS = 1000.0
DV_DEADZONE = 0.1
E_MIN = 1.0e-3
BURN_DT_S = 0.1
COAST_DT_S = 1.0
EPISODE_S = 4000.0
OBS_DIM = 11  # without `observe_clock`; with it, OBS_DIM + 1 (see `obs_dim`)
ACTION_DIM = 3  # without `done_output`; with it, ACTION_DIM + 1 (see `action_dim`)
DONE_THRESHOLD = 0.5  # u3 above it is "done", with `done_output`
# The named intents (#107), in the order of their scores u4..u9. Each named burn is at an apsis
# (true anomaly), along or against the velocity (angle from it); "done" ends the episode.
INTENTS = ("free", "raise_apoapsis", "lower_apoapsis", "raise_periapsis", "lower_periapsis", "done")
INTENT_DIM = len(INTENTS)
INTENT_BURNS = {"raise_apoapsis": (0.0, 0.0), "lower_apoapsis": (0.0, math.pi),
                "raise_periapsis": (math.pi, 0.0), "lower_periapsis": (math.pi, math.pi)}
NOW_TOL_RAD = 0.02  # a named apsis this close in true anomaly is "here": burn now, not an orbit later
INTENT_HIGH, INTENT_LOW = 0.9, 0.1  # the scores `encode` writes: picked, not picked

# Terminal reward. A crash is the worst outcome; otherwise the k10 orbital reward, halved
# unless the orbit is stable (periapsis above the atmosphere), less a cost on delta-v.
# The half keeps a gradient below 70 km (link 12: a flat region was not found) and still
# separates 69 km from 71 km by a factor of two (link 10).
REWARD_K_SCALE = 10.0
CRASH_REWARD = -1.0
DV_COST_PER_MPS = 0.2 / 1000.0

# The "dv" reward (#40): the orbit is scored by the delta-v still needed to put it on target,
# `dv_to_target_mps`, instead of by the k10 orbital reward. Everything else stays: the crash,
# the half unless stable, the price of delta-v spent. A sum of a narrow and a wide term (L2):
# the narrow one separates Gate 0a's band from a near miss (a 20 km apoapsis miss needs ~17 m/s),
# the wide one still slopes from the far starts of the hardest set (100-500 m/s away).
REWARDS = ("k10", "dv")
# When the reward is paid (#111, after C5 link 16). "none": 0 for every decision and the terminal
# reward for the last (links 1-16). "potential": potential-based shaping (Ng, Harada and Russell
# 1999). Each decision earns discount * phi(after) - phi(before), phi the state's score as
# `reward` computes it, read after the decision is flown; at the last decision phi(after) is
# the terminal reward, `finish`'s coast included. The discounted sum telescopes to
# discount**n * terminal - phi(start) = discount * (the unshaped discounted return) - phi(start):
# phi(start) depends on the start alone, so the optimum is unchanged and only the credit moves.
# "Done" earns (discount - 1) * phi, apart from what the terminal coast changes.
SHAPINGS = ("none", "potential")

# How u1 maps to delta-v above the dead zone (C5 link 3, #75 review). "linear" spreads 0-1000 m/s
# evenly, so a 10-20 m/s finishing burn is a sliver of u1 next to "done" (about a fifth of
# sigma 0.05). "squared" gives small orders more of the range: 20 m/s sits at u1 0.227 instead
# of 0.118, and sigma 0.05 spreads it by about +-16 m/s instead of +-56; a 450 m/s first burn
# becomes coarser, about +-75 m/s. The maximum, the dead zone and "done" are unchanged.
# "log" (#110, after C5 link 16): DV_LOG_D0_MPS * ((1 + DV_MAX_MPS / DV_LOG_D0_MPS)**x - 1), so x = 0 is
# exactly 0 and x = 1 is DV_MAX_MPS, and above d0 the scale is logarithmic: sigma 0.05 on u1 moves an
# order by about ln(1001) * 0.05, 35 %, wherever it is (squared: 0.4-14 m/s around 5 m/s). The
# untrained mean order (u1 near 0.5) is about 31 m/s instead of 250.
DV_ENCODINGS = ("linear", "squared", "log")
DV_LOG_D0_MPS = 1.0
# How the burn's direction is encoded (#99). "angle": u2 alone, 2 pi (u2 - 0.5) (links 1-10).
# "vector": the angle of (u2 - 0.5, u3 - 0.5). `encode` writes a vector of length VECTOR_RADIUS.
DIRECTION_ENCODINGS = ("angle", "vector")
VECTOR_RADIUS = 0.4
# How a coast is flown. "verlet": velocity-Verlet steps of COAST_DT_S throughout (links 1-5).
# "kepler": the exact two-body orbit while above the atmosphere, Verlet steps inside it
# (simulator speed, part 2). It changes results slightly, so it is opt-in.
COASTS = ("verlet", "kepler")
KEPLER_MARGIN_M = 1.0  # above the atmosphere by at least this much before a Kepler leg
DV_TO_TARGET_NARROW_MPS = 10.0
DV_TO_TARGET_WIDE_MPS = 100.0


@dataclass
class Burn:
    true_anomaly_rad: float
    dv_mps: float
    angle_rad: float
    done: bool = False  # the order ends the episode; without `done_output`, dv 0 is "done"
    intent: str = "free"  # with `intents`, which choice (#107), "done" included; otherwise always "free"


def action_dim(done_output: bool = False, direction_encoding: str = "angle", intents: bool = False) -> int:
    _check_direction(direction_encoding, done_output, intents)
    return (ACTION_DIM + (1 if done_output else 0) + (1 if direction_encoding == "vector" else 0)
            + (INTENT_DIM if intents else 0))


def obs_dim(observe_clock: bool = False) -> int:
    return OBS_DIM + 1 if observe_clock else OBS_DIM


def _dv_log(x: float) -> float:
    """The "log" scale: x in [0, 1] to delta-v, 0 at 0 and DV_MAX_MPS at 1."""
    if x >= 1.0:  # exactly the maximum, which expm1(log1p(...)) misses by an ulp
        return DV_MAX_MPS
    return min(DV_LOG_D0_MPS * math.expm1(x * math.log1p(DV_MAX_MPS / DV_LOG_D0_MPS)), DV_MAX_MPS)


def _x_log(dv_mps: float) -> float:
    """Inverse of `_dv_log`."""
    return math.log1p(max(dv_mps, 0.0) / DV_LOG_D0_MPS) / math.log1p(DV_MAX_MPS / DV_LOG_D0_MPS)


def _check_encoding(dv_encoding: str) -> None:
    if dv_encoding not in DV_ENCODINGS:
        raise ValueError(f"dv_encoding must be one of {DV_ENCODINGS}, not {dv_encoding!r}")


def _check_direction(direction_encoding: str, done_output: bool = False, intents: bool = False) -> None:
    if direction_encoding not in DIRECTION_ENCODINGS:
        raise ValueError(f"direction_encoding must be one of {DIRECTION_ENCODINGS}, not {direction_encoding!r}")
    if direction_encoding == "vector" and done_output:
        raise ValueError("direction_encoding 'vector' uses u3, which done_output also uses: not both")
    if intents and direction_encoding != "vector":
        raise ValueError("intents build on the vector action (the free burn): direction_encoding must be 'vector'")


def decode(action, dv_encoding: str = "linear", done_output: bool = False, direction_encoding: str = "angle",
           intents: bool = False) -> Burn:
    _check_encoding(dv_encoding)
    _check_direction(direction_encoding, done_output, intents)
    u = np.clip(np.asarray(action, dtype=float).reshape(-1), 0.0, 1.0)
    if intents:
        n = ACTION_DIM + 1
        if u.size < n + INTENT_DIM:
            raise ValueError(f"with intents an action is {n + INTENT_DIM} numbers, not {u.size}")
        intent = INTENTS[int(np.argmax(u[n:n + INTENT_DIM]))]
        dv = (_dv_log(u[1]) if dv_encoding == "log"
              else DV_MAX_MPS * (u[1] ** 2 if dv_encoding == "squared" else u[1]))  # no dead zone: "done" is a choice
        nu, angle = 2.0 * math.pi * u[0], math.atan2(u[3] - 0.5, u[2] - 0.5)
        if intent in INTENT_BURNS:
            nu, angle = INTENT_BURNS[intent]
        return Burn(true_anomaly_rad=nu, dv_mps=dv, angle_rad=angle, done=intent == "done", intent=intent)
    if direction_encoding == "vector":
        if u.size < ACTION_DIM + 1:
            raise ValueError(f"with direction_encoding 'vector' an action is {ACTION_DIM + 1} numbers, not {u.size}")
        burn = decode(u[:ACTION_DIM], dv_encoding)
        burn.angle_rad = math.atan2(u[3] - 0.5, u[2] - 0.5)
        return burn
    if done_output:
        if u.size < ACTION_DIM + 1:
            raise ValueError(f"with done_output an action is {ACTION_DIM + 1} numbers, not {u.size}")
        x = u[1]
        dv = _dv_log(x) if dv_encoding == "log" else DV_MAX_MPS * (x ** 2 if dv_encoding == "squared" else x)
        done = bool(u[3] > DONE_THRESHOLD)
    else:
        if u[1] <= DV_DEADZONE:
            dv = 0.0
        elif dv_encoding == "log":
            dv = _dv_log((u[1] - DV_DEADZONE) / (1.0 - DV_DEADZONE))
        elif dv_encoding == "squared":
            dv = DV_MAX_MPS * ((u[1] - DV_DEADZONE) / (1.0 - DV_DEADZONE)) ** 2
        else:
            dv = DV_MAX_MPS * (u[1] - DV_DEADZONE) / (1.0 - DV_DEADZONE)
        done = dv <= 0.0
    return Burn(true_anomaly_rad=2.0 * math.pi * u[0], dv_mps=dv, angle_rad=2.0 * math.pi * (u[2] - 0.5),
                done=done)


def encode(burn: Burn, dv_encoding: str = "linear", done_output: bool = False,
           direction_encoding: str = "angle", intents: bool = False) -> np.ndarray:
    """Inverse of `decode`, for the scripted helmsman and for tests. dv 0 encodes "done", and
    so does `burn.done`. With `intents`, the choice scores INTENT_HIGH, the rest INTENT_LOW: "done"
    when `burn.done`, `burn.intent` is "done" or dv is 0, `burn.intent` otherwise; u1 is the delta-v
    without a dead zone."""
    _check_encoding(dv_encoding)
    _check_direction(direction_encoding, done_output, intents)
    if intents:
        if burn.intent not in INTENTS:
            raise ValueError(f"intent must be one of {INTENTS}, not {burn.intent!r}")
        done = burn.done or burn.intent == "done" or burn.dv_mps <= 0.0
        scores = np.full(INTENT_DIM, INTENT_LOW)
        scores[INTENTS.index("done" if done else burn.intent)] = INTENT_HIGH
        u = encode(Burn(burn.true_anomaly_rad, 1.0, burn.angle_rad), dv_encoding, direction_encoding="vector")
        x = 0.0 if done else max(burn.dv_mps, 0.0) / DV_MAX_MPS
        u[1] = ((0.0 if done else _x_log(burn.dv_mps)) if dv_encoding == "log"
                else math.sqrt(x) if dv_encoding == "squared" else x)
        return np.append(np.clip(u, 0.0, 1.0), scores)
    if direction_encoding == "vector":
        u = encode(burn, dv_encoding)
        u[2] = 0.5 + VECTOR_RADIUS * math.cos(burn.angle_rad)
        return np.append(u, 0.5 + VECTOR_RADIUS * math.sin(burn.angle_rad))
    u0 = (burn.true_anomaly_rad % (2.0 * math.pi)) / (2.0 * math.pi)
    u2 = 0.5 + (((burn.angle_rad + math.pi) % (2.0 * math.pi)) - math.pi) / (2.0 * math.pi)
    if done_output:
        x = max(burn.dv_mps, 0.0) / DV_MAX_MPS
        u1 = _x_log(burn.dv_mps) if dv_encoding == "log" else math.sqrt(x) if dv_encoding == "squared" else x
        u3 = 1.0 if (burn.done or burn.dv_mps <= 0.0) else 0.0
        return np.clip(np.array([u0, u1, u2, u3], dtype=float), 0.0, 1.0)
    if burn.done or burn.dv_mps <= 0.0:
        u1 = 0.0
    elif dv_encoding == "log":
        u1 = DV_DEADZONE + (1.0 - DV_DEADZONE) * _x_log(burn.dv_mps)
    elif dv_encoding == "squared":
        u1 = DV_DEADZONE + (1.0 - DV_DEADZONE) * math.sqrt(burn.dv_mps / DV_MAX_MPS)
    else:  # grouped as before the squared encoding, so linear stays bit-identical
        u1 = DV_DEADZONE + (1.0 - DV_DEADZONE) * burn.dv_mps / DV_MAX_MPS
    return np.clip(np.array([u0, u1, u2], dtype=float), 0.0, 1.0)


# ------------------------------------------------------------------ orbit geometry
def relative_state(ship, planet):
    return ship.position_m - planet.position_m, np.asarray(ship.velocity_mps, dtype=float)


def _eccentricity_vector(r, v, mu, r_norm) -> np.ndarray:
    return ((v @ v - mu / r_norm) * r - (r @ v) * v) / mu


def eccentricity_vector(ship, planet) -> np.ndarray:
    r, v = relative_state(ship, planet)
    return _eccentricity_vector(r, v, planet.gravitational_parameter, norm2(r))


def true_anomaly(ship, planet) -> float:
    """In [0, 2 pi): 0 at periapsis, pi at apoapsis. Undefined (returned as nan) for e < E_MIN."""
    r, v = relative_state(ship, planet)
    r_norm = norm2(r)  # once: the same value the two uses would each compute
    e_vec = _eccentricity_vector(r, v, planet.gravitational_parameter, r_norm)
    e = norm2(e_vec)
    if e < E_MIN:
        return float("nan")
    cos_nu = float(np.clip(e_vec @ r / (e * r_norm), -1.0, 1.0))
    nu = math.acos(cos_nu)
    return nu if r @ v >= 0.0 else 2.0 * math.pi - nu


def _true_anomaly_any_e(r, v, e_vec, e: float) -> float:
    """`true_anomaly`'s convention without its E_MIN cut-off; nan only for e = 0."""
    if e <= 0.0:
        return float("nan")
    cos_nu = float(np.clip(e_vec @ r / (e * math.sqrt(float(r @ r))), -1.0, 1.0))
    nu = math.acos(cos_nu)
    return nu if r @ v >= 0.0 else 2.0 * math.pi - nu


def burn_direction(ship, planet, angle_rad: float) -> np.ndarray:
    """Unit vector `angle_rad` from the velocity, positive towards the radially-out side."""
    r, v = relative_state(ship, planet)
    v_hat = v / norm2(v)
    n_hat = np.array([-v_hat[1], v_hat[0]])
    if n_hat @ r < 0.0:
        n_hat = -n_hat
    return math.cos(angle_rad) * v_hat + math.sin(angle_rad) * n_hat


# ------------------------------------------------------------------ the executor
class HelmsmanEpisode:
    """One episode: a start state, up to `decisions_max` ordered burns, a judged final orbit."""

    def __init__(self, ship, planet, target_alt_m: float = 75.0e3, decisions_max: int = DECISIONS_MAX,
                 episode_s: float = EPISODE_S, reward: str = "k10", dv_encoding: str = "linear",
                 done_output: bool = False, coast: str = "verlet", observe_clock: bool = False,
                 direction_encoding: str = "angle", intents: bool = False, shaping: str = "none",
                 discount: float = 0.99):
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}, not {reward!r}")
        if dv_encoding not in DV_ENCODINGS:
            raise ValueError(f"dv_encoding must be one of {DV_ENCODINGS}, not {dv_encoding!r}")
        if coast not in COASTS:
            raise ValueError(f"coast must be one of {COASTS}, not {coast!r}")
        if shaping not in SHAPINGS:
            raise ValueError(f"shaping must be one of {SHAPINGS}, not {shaping!r}")
        if not 0.0 < discount <= 1.0:
            raise ValueError(f"discount must be in (0, 1], not {discount!r}")
        _check_direction(direction_encoding, done_output, intents)
        if int(decisions_max) != decisions_max or decisions_max < 1:
            raise ValueError(f"decisions_max must be a whole number >= 1, not {decisions_max!r}")
        self.ship, self.planet = ship, planet
        self.target_alt_m = target_alt_m
        self.reward_mode = reward
        self.dv_encoding = dv_encoding
        self.decisions_max = decisions_max
        self.done_output = bool(done_output)
        self.coast = coast
        self.observe_clock = bool(observe_clock)
        self.direction_encoding = direction_encoding
        self.intents = bool(intents)
        self.intent_log = []  # with intents: each decision's choice, "done" included
        self.shaping, self.discount = shaping, float(discount)
        self._phi = None  # with "potential" shaping: the score of the state before the next decision
        self.terminal_reward = None  # the unshaped terminal reward, once the episode is done
        self.episode_s = episode_s
        self.t = 0.0
        self.decisions = 0
        self.done = False
        self.ended_by = None  # "done", "crash", "cap" or "clock", once the episode is done
        self.burns = []  # (t_start, ordered dv, delivered dv)
        self.ship.throttle = 0.0
        self.ship.pitch_rate_radps = 0.0
        self.ship.calculate_properties(planet=planet)
        self.ship.calculate_velocity_r_fi_mps(planet=planet)
        self.ship.calculate_ra_rp(planet=planet)

    @classmethod
    def from_environment(cls, env: Environment, **kwargs) -> "HelmsmanEpisode":
        """Take an `Environment`'s start state (fixed start or curriculum draw) and its vehicle."""
        return cls(env.ship, env.planet, target_alt_m=env.target_alt_m, **kwargs)

    # --------------------------------------------------------------- observation
    def observe(self) -> np.ndarray:
        ship, planet, tgt = self.ship, self.planet, self.target_alt_m
        if ship.crashed:
            return np.zeros(obs_dim(self.observe_clock))
        a_t = planet.radius_m + tgt
        v_t = planet.orbital_velocity_mps(tgt)
        e = ship.eccentricity if np.isfinite(ship.eccentricity) else 2.0
        a = ship.semi_major_axis_m if np.isfinite(ship.semi_major_axis_m) else 10.0 * a_t
        ra = ship.r_apoapsis if np.isfinite(ship.r_apoapsis) else 10.0 * a_t
        rp = ship.r_periapsis if np.isfinite(ship.r_periapsis) else 0.0
        nu = true_anomaly(ship, planet)
        sin_nu, cos_nu = (0.0, 0.0) if not np.isfinite(nu) else (math.sin(nu), math.cos(nu))
        fuel0 = ship.initial_fuel_mass_kg if ship.initial_fuel_mass_kg > 0 else 1.0
        obs = np.array([
            (ship.current_alt_m - tgt) / tgt,
            ship.velocity_r_fi_mps[0] / v_t,
            ship.velocity_r_fi_mps[1] / v_t,
            e,
            (a - a_t) / a_t,
            (rp - planet.radius_m) / tgt,
            (ra - planet.radius_m) / tgt,
            sin_nu,
            cos_nu,
            ship.total_fuel_mass_kg / fuel0,
            (self.decisions_max - self.decisions) / self.decisions_max,
        ], dtype=float)
        if self.observe_clock:
            obs = np.append(obs, min(max((self.episode_s - self.t) / self.episode_s, 0.0), 1.0))
        return np.nan_to_num(np.clip(obs, -5.0, 5.0), nan=0.0)

    # ------------------------------------------------------------------- motion
    def _step(self, dt: float):
        self.ship.make_force_iteration(dt=dt, planet=self.planet)
        self.t += dt

    def coast_to(self, nu_target: float):
        """Engine off until the vehicle passes true anomaly `nu_target`, crashes, or the episode
        ends. Returns at once if the true anomaly is undefined or the orbit is not bound."""
        self.ship.throttle = 0.0
        two_pi = 2.0 * math.pi
        nu = true_anomaly(self.ship, self.planet)
        if not np.isfinite(nu) or not (np.isfinite(self.ship.eccentricity) and self.ship.eccentricity < 1.0):
            return
        to_go = (nu_target - nu) % two_pi
        if to_go < 1.0e-6 or to_go > two_pi - 1.0e-6:
            return
        while not self.ship.crashed and self.t < self.episode_s:
            if self.coast == "kepler":
                leg = self._kepler_leg(self.episode_s, nu_target)
                if leg in ("arrived", "time"):
                    return
                if leg == "entered":  # at the atmosphere's edge: Verlet steps from here
                    nu = true_anomaly(self.ship, self.planet)
                    if not np.isfinite(nu):
                        return
                    to_go = (nu_target - nu) % two_pi
                    continue
            self._step(COAST_DT_S)
            nu = true_anomaly(self.ship, self.planet)
            if not np.isfinite(nu):
                return
            now = (nu_target - nu) % two_pi
            if now > to_go:  # wrapped past the target
                return
            to_go = now

    def coast_until(self, t_end: float):
        self.ship.throttle = 0.0
        while not self.ship.crashed and self.t < t_end:
            if self.coast == "kepler":
                leg = self._kepler_leg(t_end)
                if leg == "time":
                    return
                if leg == "entered":
                    continue
            self._step(min(COAST_DT_S, t_end - self.t))

    def _kepler_leg(self, t_end: float, nu_target: float = None):
        """Coast on the exact two-body orbit, if the vehicle is above the atmosphere on a bound
        orbit, to whichever comes first: `nu_target` ("arrived"), `t_end` ("time"), or the
        orbit's descent through the atmosphere's edge ("entered"). Returns None, having done
        nothing, when it does not apply; the caller then takes a Verlet step."""
        ship, planet = self.ship, self.planet
        r_edge = planet.radius_m + planet.altitude_cutoff_m
        r, v = relative_state(ship, planet)
        if ship.crashed or math.sqrt(float(r @ r)) < r_edge + KEPLER_MARGIN_M:
            return None
        mu = planet.gravitational_parameter
        a = kepler.semi_major_axis_m(r, v, mu)
        if not math.isfinite(a):
            return None
        e_vec = eccentricity_vector(ship, planet)
        e = math.sqrt(float(e_vec @ e_vec))
        legs = [(t_end - self.t, "time")]
        nu0 = _true_anomaly_any_e(r, v, e_vec, e)
        if nu_target is not None:
            if not np.isfinite(nu0):
                return None
            legs.append((kepler.time_between(nu0, nu_target, e, a, mu), "arrived"))
        nu_entry = kepler.entry_true_anomaly(r_edge, e, a)
        if np.isfinite(nu_entry):
            if not np.isfinite(nu0):
                return None
            legs.append((kepler.time_between(nu0, nu_entry, e, a, mu), "entered"))
        # The earliest leg wins. On a tie, min() compares the labels' text, so "arrived" beats
        # "entered" beats "time": any of them stops the coast at the same instant, so the
        # choice changes no state, only which branch the caller takes.
        dt, what = min(legs)
        if dt > 0.0:
            r1, v1 = kepler.propagate(r, v, mu, dt)
            ship.position_m = planet.position_m + r1
            ship.velocity_mps = planet.velocity_mps + v1
            ship.calculate_properties(planet=planet)
            ship.calculate_total_acceleration_mps2(planet=planet)
            ship.calculate_velocity_r_fi_mps(planet=planet)
            ship.calculate_ra_rp(planet=planet)
        self.t = t_end if what == "time" else self.t + dt
        return what

    def burn(self, dv_mps: float, angle_rad: float) -> float:
        """Point along `angle_rad` from the velocity at once, hold that inertial attitude, and
        burn until `dv_mps` of thrust acceleration is delivered or the tanks are dry. Returns
        the delta-v delivered."""
        ship = self.ship
        d = burn_direction(ship, self.planet, angle_rad)
        ship.attitude_rad = math.atan2(float(d[1]), float(d[0]))
        ship.pitch_rate_radps = 0.0
        start = ship.dv_spent_mps
        while not ship.crashed and self.t < self.episode_s:
            remaining = dv_mps - (ship.dv_spent_mps - start)
            if remaining <= 1.0e-6:
                break
            ship.calculate_properties(planet=self.planet)
            if ship.current_total_thrust_n <= 0.0:  # tanks dry
                break
            accel = ship.current_total_thrust_n / ship.total_mass_kg
            ship.throttle = 100.0 * min(1.0, remaining / (accel * BURN_DT_S))
            if not ship.engines_operational:  # needs the throttle set to tell
                break
            self._step(BURN_DT_S)
        ship.throttle = 0.0
        return ship.dv_spent_mps - start

    # --------------------------------------------------------------------- step
    def step(self, action) -> float:
        """Carry out one decision. Returns the reward: without shaping, 0 until the episode is
        done, then the terminal reward; with "potential" shaping, the change in the state's score
        (SHAPINGS)."""
        if self.done:
            raise RuntimeError("episode is done")
        if self.shaping == "potential" and self._phi is None:
            self._phi = self.reward()  # phi(start): nothing has moved yet
        order = decode(action, self.dv_encoding, self.done_output, self.direction_encoding, self.intents)
        self.decisions += 1
        if self.intents:
            self.intent_log.append(order.intent)
        # With intents every order but "done" coasts to its point, a 0 m/s one included: 0 is the
        # limit of a small burn, not a stop and not a "do nothing here" (#107, review of #108).
        if not order.done and (order.dv_mps > 0.0 or self.intents):
            nu = order.true_anomaly_rad
            if order.intent != "free":  # the named apsis: now if within NOW_TOL_RAD of it
                nu = _now_or(self.ship, self.planet, nu, NOW_TOL_RAD)
            self.coast_to(nu)
            if not self.ship.crashed and self.t < self.episode_s:
                t0 = self.t
                delivered = self.burn(order.dv_mps, order.angle_rad)
                self.burns.append((t0, order.dv_mps, delivered))
        if order.done or self.decisions >= self.decisions_max or self.ship.crashed \
                or self.t >= self.episode_s:
            self.ended_by = ("done" if order.done else "crash" if self.ship.crashed
                             else "cap" if self.decisions >= self.decisions_max else "clock")
            return self._pay(self.finish())
        return self._pay(None)

    def _pay(self, terminal):
        """The decision's reward, given the terminal reward if the episode just ended (else None)."""
        if self.shaping == "none":
            return 0.0 if terminal is None else terminal
        after = self.reward() if terminal is None else terminal
        paid = self.discount * after - self._phi
        self._phi = after
        return paid

    def finish(self) -> float:
        self.done = True
        if not self.ship.crashed and not is_stable_orbit(self.ship, self.planet):
            self.coast_until(self.episode_s)
        self.terminal_reward = self.reward()
        return self.terminal_reward

    # ------------------------------------------------------------------- scoring
    @property
    def outcome(self) -> str:
        if self.ship.crashed:
            return "crashed"
        if not (np.isfinite(self.ship.eccentricity) and self.ship.eccentricity < 1.0):
            return "escaped"
        if is_on_target(self.ship, self.planet, self.target_alt_m):
            return "on_target"
        return "stable" if is_stable_orbit(self.ship, self.planet) else "decaying"

    def reward(self) -> float:
        ship = self.ship
        if ship.crashed:
            return CRASH_REWARD
        if self.reward_mode == "dv":
            orb = dv_to_target_score(dv_to_target_mps(ship, self.planet, self.target_alt_m))
        else:
            orb = orbital_reward(ship.r_apoapsis, ship.r_periapsis, self.planet.radius_m, self.target_alt_m,
                                 k_scale=REWARD_K_SCALE)
        stable = is_stable_orbit(ship, self.planet)
        return orb * (0.5 + 0.5 * stable) - DV_COST_PER_MPS * ship.dv_spent_mps


# ------------------------------------------------------------------ delta-v to target
def dv_to_target_mps(ship, planet, target_alt_m: float) -> float:
    """Delta-v still needed to put a bound orbit on a circular orbit at the target altitude, by
    two impulsive burns along the velocity (vis-viva): at one apsis, move the other apsis to the
    target radius; then, at the target radius, circularise. The cheaper of starting at the
    periapsis or at the apoapsis. This is the scripted helmsman's own plan (`scripted_order`),
    priced before it is flown; with one apsis on target it is one burn.

    An orbit that is not bound returns `DV_MAX_MPS`, the largest single order: the reward then
    sees it as far away, which it is."""
    ra, rp = ship.r_apoapsis, ship.r_periapsis
    if not (np.isfinite(ra) and np.isfinite(rp) and np.isfinite(ship.eccentricity)
            and ship.eccentricity < 1.0):
        return DV_MAX_MPS
    r_t = planet.radius_m + target_alt_m
    cost = min(dv_two_burn_mps(planet.gravitational_parameter, rp, ra, r_t, at) for at in (rp, ra))
    return float(min(cost, DV_MAX_MPS))


def dv_two_burn_mps(mu: float, rp: float, ra: float, r_t: float, at: float) -> float:
    """Apsis-to-apsis cost from the orbit (rp, ra) to the circle r_t, burning first at `at`."""
    def speed(r, r1, r2):  # vis-viva on the orbit with apsides r1, r2
        return math.sqrt(mu * (2.0 / r - 2.0 / (r1 + r2)))
    first = abs(speed(at, at, r_t) - speed(at, rp, ra))
    second = abs(math.sqrt(mu / r_t) - speed(r_t, at, r_t))
    return first + second


def dv_to_target_score(dv_mps: float) -> float:
    """1 on target, falling with the delta-v still needed: half on a narrow scale, half on a wide
    one (L2)."""
    return 0.5 * math.exp(-dv_mps / DV_TO_TARGET_NARROW_MPS) + 0.5 * math.exp(-dv_mps / DV_TO_TARGET_WIDE_MPS)


# ------------------------------------------------------------------ scripted helmsman
def scripted_order(episode: HelmsmanEpisode, apsis_tol_m: float = 2.5e3) -> np.ndarray:
    """Apsis-to-apsis baseline, from vis-viva (CLAUDE.md, Verification: scripted first).

    Every burn is along the velocity at an apsis and puts the other apsis at the target radius.
    - On target: done.
    - If one apsis is within `apsis_tol_m` of the target radius, burn at it: that sets the
      other apsis to the target too.
    - Otherwise fix the apsis further from the target, by burning at the other one.

    A finite burn misses by a few km (a 400 m/s burn lasts ~26 s), so this takes 1 to 4 burns.

    With `intents` (#107) each apsis burn is ordered by name (a burn at the apoapsis that raises
    is "raise_periapsis", and so on) and flies exactly as before; on target it orders "done". Only
    the brake on an orbit that is not bound needs the free burn.
    """
    ship, planet = episode.ship, episode.planet
    r_t = planet.radius_m + episode.target_alt_m
    if is_on_target(ship, planet, episode.target_alt_m):
        return encode(Burn(0.0, 0.0, 0.0), episode.dv_encoding, episode.done_output, episode.direction_encoding,
                      episode.intents)

    ra, rp = ship.r_apoapsis, ship.r_periapsis
    if not (np.isfinite(ra) and np.isfinite(ship.eccentricity) and ship.eccentricity < 1.0):
        # not bound: brake along the velocity, here, to the speed of an orbit from here to r_t
        r, v = relative_state(ship, planet)
        r_now = norm2(r)
        v_needed = math.sqrt(2.0 * planet.gravitational_parameter * r_t / (r_now * (r_now + r_t)))
        dv = v_needed - norm2(v)
        return encode(Burn(_now_or(ship, planet, 0.0), abs(dv), 0.0 if dv >= 0.0 else math.pi),
                      episode.dv_encoding, episode.done_output, episode.direction_encoding, episode.intents)

    if abs(ra - r_t) <= apsis_tol_m:
        at_apoapsis = True
    elif abs(rp - r_t) <= apsis_tol_m:
        at_apoapsis = False
    else:
        at_apoapsis = abs(rp - r_t) >= abs(ra - r_t)  # fix the worse apsis from the other one
    return encode(_apsis_burn(ship, planet, at_apoapsis, r_t), episode.dv_encoding, episode.done_output,
                  episode.direction_encoding, episode.intents)


def _now_or(ship, planet, nu: float, tol_rad: float = NOW_TOL_RAD) -> float:
    """`nu`, or the vehicle's own true anomaly when it is within `tol_rad` of `nu` (so the burn
    starts now rather than an orbit later)."""
    nu_now = true_anomaly(ship, planet)
    if not np.isfinite(nu_now):
        return nu
    return nu_now if abs(((nu - nu_now + math.pi) % (2.0 * math.pi)) - math.pi) < tol_rad else nu


def _apsis_burn(ship, planet, at_apoapsis: bool, r_other: float) -> Burn:
    mu = planet.gravitational_parameter
    r_a = ship.r_apoapsis if at_apoapsis else ship.r_periapsis
    v_there = math.sqrt(mu * (2.0 / r_a - 1.0 / ship.semi_major_axis_m))
    v_needed = math.sqrt(2.0 * mu * r_other / (r_a * (r_a + r_other)))
    dv = v_needed - v_there
    nu = _now_or(ship, planet, math.pi if at_apoapsis else 0.0)
    intent = (("raise_" if dv >= 0.0 else "lower_") + ("periapsis" if at_apoapsis else "apoapsis"))
    return Burn(nu, abs(dv), 0.0 if dv >= 0.0 else math.pi, intent=intent)


def fly(episode: HelmsmanEpisode, policy) -> HelmsmanEpisode:
    """Run `policy(episode) -> action` until the episode is done."""
    while not episode.done:
        episode.step(policy(episode))
    return episode

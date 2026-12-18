"""The pilot (Gate 0p, #119; ROADMAP *Gate 0p, the pilot*): flies one order of the helmsman's
through the vehicle's own turn rate and throttle, where the exact executor (`HelmsmanEpisode.burn`)
points at once.

An order is (where, how much, which way): the true anomaly `nu` at which to burn, the delta-v,
and the direction as an angle from the velocity there (`helmsman.burn_direction`). A pilot is
any object with

    fly(episode, nu, dv_mps, angle_rad) -> Flight or None

which coasts the episode to `nu` (`HelmsmanEpisode.coast_to`), turns, burns, and returns what it
did, or None if the burn never started (a crash, or the episode's clock). It is given to the
episode as `HelmsmanEpisode(..., pilot=ScriptedPilot())`; without one the exact executor flies.
The pilot turns only through `Rocket.command_pitch_rate`, under the vehicle's rate cap
(`max_pitch_rate_radps`) and angular acceleration (`max_pitch_accel_radps2`: reaction wheels and
gimbal together). Δv is the vehicle's own `dv_spent_mps`, the thrust acceleration integrated
over every step, so a burn in the wrong direction counts in full.

`ScriptedPilot` is the scripted baseline (CLAUDE.md, Verification): turn first, then burn.
- During the coast to `nu` it turns to where the burn will point there: the order's direction
  at `nu`, predicted on the two-body orbit from the current state, refreshed every step (a lead
  turn). The scripted helmsman's coasts are 900-1400 s long; a turn takes at most about 50 s.
- At `nu` it turns in place, engine off, until it points within `cone_rad` of the order's
  direction as it is then (a burn ordered "now" starts here, from the start attitude).
- Then it holds that inertial attitude and burns at full throttle, the last step throttled down
  to deliver the ordered Δv, as the exact executor does.
It steers with `baselines.pitch_rate_towards`, which brakes on the reaction wheels' authority
alone (the gimbal's goes with the throttle). Turning in place is stepped at `BURN_DT_S`.
"""

import math
from dataclasses import dataclass

import numpy as np

from ksp_sim import kepler
from ksp_sim.baselines import pitch_rate_towards
from ksp_sim.helmsman import (BURN_DT_S, DV_LOG_D0_MPS, DV_MAX_MPS, E_MIN, burn_direction, direction_from,
                              eccentricity_vector, relative_state, true_anomaly)
from ksp_sim.mathutil import wrap_pi

IGNITION_CONE_RAD = math.radians(1.0)


@dataclass
class Flight:
    """What one order cost: when it was given, reached and ignited, and what was delivered."""
    t_order_s: float        # the decision's time: the coast to `nu` starts here
    t_arrive_s: float       # the coast's end, where the exact executor would ignite
    t_ignite_s: float       # the engine's start, after the turn in place
    ordered_mps: float
    delivered_mps: float    # `dv_spent_mps` during the burn
    error_at_ignition_rad: float  # pointing error from the order's direction at ignition
    max_error_in_burn_rad: float  # largest pointing error from the held attitude while burning

    @property
    def turn_s(self) -> float:
        """The ignition delay: time spent turning in place at the order's point."""
        return self.t_ignite_s - self.t_arrive_s


def _attitude(d) -> float:
    return math.atan2(float(d[1]), float(d[0]))


def predicted_attitude(ship, planet, nu: float, angle_rad: float) -> float:
    """The inertial attitude of the order's direction at true anomaly `nu`, on the two-body
    orbit through the current state; the direction here when that is undefined (e < E_MIN, or
    not bound)."""
    r, v = relative_state(ship, planet)
    mu = planet.gravitational_parameter
    a = kepler.semi_major_axis_m(r, v, mu)
    e_vec = eccentricity_vector(ship, planet)
    e = math.sqrt(float(e_vec @ e_vec))
    nu0 = true_anomaly(ship, planet)
    if not (math.isfinite(a) and e >= E_MIN and np.isfinite(nu0)):
        return _attitude(burn_direction(ship, planet, angle_rad))
    r1, v1 = kepler.propagate(r, v, mu, kepler.time_between(nu0, nu, e, a, mu))
    return _attitude(direction_from(r1, v1, angle_rad))


def _rate_demand(ship, attitude_rad: float, dt: float) -> float:
    """Normalised rate demand towards an inertial attitude (`pitch_rate_towards` works in
    angles from the local vertical)."""
    return pitch_rate_towards(ship, wrap_pi(attitude_rad - ship.up_angle_rad), dt)


class ScriptedPilot:
    """Turn first, then burn; see the module's docstring. `flights` keeps one `Flight` per order
    whose burn started."""

    def __init__(self, cone_rad: float = IGNITION_CONE_RAD):
        self.cone_rad = cone_rad
        self.flights = []

    def fly(self, episode, nu: float, dv_mps: float, angle_rad: float):
        ship, planet = episode.ship, episode.planet
        t_order = episode.t

        def lead(dt):
            ship.command_pitch_rate(_rate_demand(ship, predicted_attitude(ship, planet, nu, angle_rad), dt), dt)

        episode.coast_to(nu, on_step=lead)
        if not self._alive(episode):
            return None
        t_arrive = episode.t
        if dv_mps <= 0.0:  # nothing to fly (a 0 m/s order with intents): no turn, as the exact executor
            return self._record(t_order, t_arrive, t_arrive, dv_mps, 0.0, 0.0, 0.0)
        # turn in place, engine off, to the order's direction as it is now
        while True:
            hold = _attitude(burn_direction(ship, planet, angle_rad))
            error = abs(wrap_pi(hold - ship.attitude_rad))
            if error <= self.cone_rad or not self._alive(episode):
                break
            ship.throttle = 0.0
            ship.command_pitch_rate(_rate_demand(ship, hold, BURN_DT_S), BURN_DT_S)
            episode._step(BURN_DT_S)
        if not self._alive(episode):
            return None
        t_ignite = episode.t
        start = ship.dv_spent_mps
        max_error = 0.0
        while self._alive(episode):
            remaining = dv_mps - (ship.dv_spent_mps - start)
            if remaining <= 1.0e-6:
                break
            ship.calculate_properties(planet=planet)
            if ship.current_total_thrust_n <= 0.0:  # tanks dry
                break
            ship.throttle = self._throttle(remaining, ship.current_total_thrust_n / ship.total_mass_kg)
            if not ship.engines_operational:  # needs the throttle set to tell
                break
            ship.command_pitch_rate(_rate_demand(ship, hold, BURN_DT_S), BURN_DT_S)
            max_error = max(max_error, abs(wrap_pi(hold - ship.attitude_rad)))
            episode._step(BURN_DT_S)
        ship.throttle = 0.0
        return self._record(t_order, t_arrive, t_ignite, dv_mps, ship.dv_spent_mps - start, error, max_error)

    @staticmethod
    def _throttle(remaining_mps: float, accel_mps2: float) -> float:
        """Full throttle, and on the last step just enough for what is left (as `burn`)."""
        return 100.0 * min(1.0, remaining_mps / (accel_mps2 * BURN_DT_S))

    @staticmethod
    def _alive(episode) -> bool:
        return not episode.ship.crashed and episode.t < episode.episode_s

    def _record(self, *fields) -> Flight:
        flight = Flight(*fields)
        self.flights.append(flight)
        return flight


# ------------------------------------------------------------------ the learned pilot (#123)
# Gate 0p, step two. The policy acts from the order's point to the burn's end: every
# `DECISION_S` it sets a rate demand and a throttle, held for that many `BURN_DT_S` steps. It owns
# ignition (it may burn while it turns) and the throttle; the burn still ends where the Δv spent
# reaches the order (the last step trimmed), as the exact executor's. The lead turn during the
# coast stays `ScriptedPilot`'s: link 20 found it costs nothing measurable.
DECISION_S = 0.5
ORDER_S_MAX = 120.0  # from the order's point: an order not delivered by then ends where it is
PILOT_OBS_DIM = 12
PILOT_ACTION_DIM = 2  # (u0, u1) in (0, 1): rate demand 2 u0 - 1, throttle by `throttle_fraction`
CORRECTION_CAP = 2.0  # the order's score is -min(correction / max(ordered, DV_FLOOR), cap)
DV_FLOOR_MPS = 10.0
FAILED_SCORE = -CORRECTION_CAP  # a crash, or an orbit that is not bound, during the order
# How u1 sets the throttle (#125). "linear": 100 u1, link 21's. Its policy head is a sigmoid, so
# a mean action never reaches zero throttle. "off-half": 100 clip(2 u1 - 1, 0, 1), so the lower
# half of u1 is engine off: zero throttle is a region of the action space, not its edge.
THROTTLE_MAPS = ("linear", "off-half")
# How the order's size enters the observation (#127). "linear": order / 1000 m/s, links 21-22's,
# so every small order sits in a sliver of the input (10-60 m/s is 0.01-0.06). "log": the
# helmsman's log scale (#110), ln(1 + order / DV_LOG_D0_MPS) / ln(1 + DV_MAX_MPS / DV_LOG_D0_MPS),
# 0 at 0 and 1 at 1000 m/s: 10-60 m/s is 0.35-0.60. It replaces the linear entry in place, so the
# observation keeps PILOT_OBS_DIM and a seed's initial weights are the same under both.
ORDER_ENCODINGS = ("linear", "log")


def throttle_fraction(u1: float, mapping: str = "linear") -> float:
    """The throttle, as a fraction of full, for the action u1 (clipped into [0, 1])."""
    u = float(np.clip(u1, 0.0, 1.0))
    if mapping == "linear":
        return u
    if mapping == "off-half":
        return float(np.clip(2.0 * u - 1.0, 0.0, 1.0))
    raise ValueError(f"throttle mapping must be one of {THROTTLE_MAPS}, not {mapping!r}")


def order_size_obs(ordered_mps: float, encoding: str = "linear") -> float:
    """The order's size as the observation carries it (`ORDER_ENCODINGS`)."""
    if encoding == "linear":
        return ordered_mps / 1000.0
    if encoding == "log":
        return math.log1p(max(ordered_mps, 0.0) / DV_LOG_D0_MPS) / math.log1p(DV_MAX_MPS / DV_LOG_D0_MPS)
    raise ValueError(f"order encoding must be one of {ORDER_ENCODINGS}, not {encoding!r}")


def _speed(mu: float, r: float, rp: float, ra: float) -> float:
    """Vis-viva at radius r on the orbit with apsides rp, ra."""
    return math.sqrt(max(mu * (2.0 / r - 2.0 / (rp + ra)), 0.0))


def correction_dv_mps(mu: float, rp1: float, ra1: float, rp2: float, ra2: float) -> float:
    """Δv to take the orbit (rp1, ra1) to (rp2, ra2) the scripted helmsman's way, apsis to apsis:
    one burn at an apsis moves the other apsis, a second at the new other apsis moves the
    first. The cheaper of the two orders. Orientation is ignored, as the helmsman ignores it."""
    def via(r_fixed, r_other1, r_target_other, r_target_fixed):
        # burn at r_fixed: the other apsis r_other1 -> r_target_other
        dv1 = abs(_speed(mu, r_fixed, r_fixed, r_target_other) - _speed(mu, r_fixed, r_fixed, r_other1))
        # burn at r_target_other: r_fixed -> r_target_fixed
        dv2 = abs(_speed(mu, r_target_other, r_target_fixed, r_target_other)
                  - _speed(mu, r_target_other, r_fixed, r_target_other))
        return dv1 + dv2
    return min(via(rp1, ra1, ra2, rp2), via(ra1, rp1, rp2, ra2))


def order_score(correction_mps: float, ordered_mps: float) -> float:
    """The learned pilot's reward for one order: minus the correction Δv, as a share of the
    order (at least `DV_FLOOR_MPS`), capped at `CORRECTION_CAP`. 0 is the exact executor."""
    return -min(correction_mps / max(ordered_mps, DV_FLOOR_MPS), CORRECTION_CAP)


def observe_order(ship, planet, angle_rad: float, ordered_mps: float, delivered_mps: float,
                  t_since_point_s: float, order_encoding: str = "linear") -> np.ndarray:
    """What the learned pilot sees each decision: the pointing error to the order's direction
    as it is now (sin, cos), its turn rate, the Δv still to deliver and the order's size, the
    time since the point, the order's angle from the velocity (sin, cos), the radial speed, the
    altitude, the thrust acceleration at full throttle, and the throttle. The order's size is
    encoded by `order_encoding` (`ORDER_ENCODINGS`)."""
    d = burn_direction(ship, planet, angle_rad)
    error = wrap_pi(_attitude(d) - ship.attitude_rad)
    accel = ship.current_total_thrust_n / ship.total_mass_kg if ship.total_mass_kg > 0.0 else 0.0
    obs = np.array([
        math.sin(error), math.cos(error),
        ship.pitch_rate_radps / ship.max_pitch_rate_radps,
        (ordered_mps - delivered_mps) / max(ordered_mps, DV_FLOOR_MPS),
        order_size_obs(ordered_mps, order_encoding),
        t_since_point_s / 60.0,
        math.sin(angle_rad), math.cos(angle_rad),
        float(ship.velocity_r_fi_mps[0]) / 300.0,
        (ship.current_alt_m - 75.0e3) / 75.0e3,
        accel / 20.0,
        ship.throttle / 100.0,
    ], dtype=float)
    return np.nan_to_num(np.clip(obs, -5.0, 5.0), nan=0.0)


class LearnedPilot(ScriptedPilot):
    """A policy `policy(obs) -> (u0, u1)` flies each order from its point (see above). With
    `score`, each order is also flown by the exact executor from a copy of the same state at the
    point, and the Flight gets the correction Δv between the two orbits and the order's score
    (`order_score`): the training reward. `order_hook(episode, dv, angle) -> (dv, angle)`, if
    given, changes the order the pilot and its reference fly (training perturbations).
    `throttle_map` is how u1 sets the throttle (`THROTTLE_MAPS`); `order_encoding` is how the
    order's size enters the observation (`ORDER_ENCODINGS`)."""

    def __init__(self, policy, score: bool = False, order_hook=None, throttle_map: str = "linear",
                 order_encoding: str = "linear"):
        super().__init__()
        if throttle_map not in THROTTLE_MAPS:
            raise ValueError(f"throttle_map must be one of {THROTTLE_MAPS}, not {throttle_map!r}")
        if order_encoding not in ORDER_ENCODINGS:
            raise ValueError(f"order_encoding must be one of {ORDER_ENCODINGS}, not {order_encoding!r}")
        self.policy, self.score, self.order_hook = policy, score, order_hook
        self.throttle_map, self.order_encoding = throttle_map, order_encoding
        self.orders = []  # per order the policy flew: (its number of decisions, its Flight)

    def fly(self, episode, nu: float, dv_mps: float, angle_rad: float):
        import copy
        ship, planet = episode.ship, episode.planet
        t_order = episode.t
        if self.order_hook is not None:
            dv_mps, angle_rad = self.order_hook(episode, dv_mps, angle_rad)

        def lead(dt):
            ship.command_pitch_rate(_rate_demand(ship, predicted_attitude(ship, planet, nu, angle_rad), dt), dt)

        episode.coast_to(nu, on_step=lead)
        if not self._alive(episode):
            return None
        t_point = episode.t
        if dv_mps <= 0.0:
            return self._record(t_order, t_point, t_point, dv_mps, 0.0, 0.0, 0.0)
        reference = None
        if self.score:
            reference = copy.copy(episode)
            reference.ship = copy.deepcopy(ship, {id(planet): planet})
            reference.burn(dv_mps, angle_rad)
        start = ship.dv_spent_mps
        t_ignite, error_at_ignition, max_error, n = None, 0.0, 0.0, 0
        steps = int(round(DECISION_S / BURN_DT_S))
        done = False
        while not done and self._alive(episode) and episode.t - t_point < ORDER_S_MAX:
            ship.calculate_properties(planet=planet)
            delivered = ship.dv_spent_mps - start
            u = np.asarray(self.policy(observe_order(ship, planet, angle_rad, dv_mps, delivered,
                                                     episode.t - t_point, self.order_encoding)), dtype=float)
            n += 1
            rate = 2.0 * float(np.clip(u[0], 0.0, 1.0)) - 1.0
            throttle = throttle_fraction(u[1], self.throttle_map)
            for _ in range(steps):
                remaining = dv_mps - (ship.dv_spent_mps - start)
                if remaining <= 1.0e-6 or not self._alive(episode):
                    done = True
                    break
                ship.calculate_properties(planet=planet)
                if ship.current_total_thrust_n <= 0.0:  # tanks dry
                    done = True
                    break
                accel = ship.current_total_thrust_n / ship.total_mass_kg
                ship.throttle = 100.0 * min(throttle, remaining / (accel * BURN_DT_S))
                if ship.throttle > 0.0 and not ship.engines_operational:  # reads False at throttle 0
                    done = True
                    break
                ship.command_pitch_rate(rate, BURN_DT_S)
                if ship.throttle > 0.0:
                    error = abs(wrap_pi(_attitude(burn_direction(ship, planet, angle_rad)) - ship.attitude_rad))
                    if t_ignite is None:
                        t_ignite, error_at_ignition = episode.t, error
                    max_error = max(max_error, error)
                episode._step(BURN_DT_S)
        ship.throttle = 0.0
        flight = self._record(t_order, t_point, episode.t if t_ignite is None else t_ignite, dv_mps,
                              ship.dv_spent_mps - start, error_at_ignition, max_error)
        if reference is not None:
            flight.correction_mps, score = self._compare(episode, reference)
            flight.score = order_score(flight.correction_mps, dv_mps) if score is None else score
        self.orders.append((n, flight))
        return flight

    @staticmethod
    def _compare(episode, reference):
        mu = episode.planet.gravitational_parameter
        a, b = episode.ship, reference.ship
        for s in (a, b):
            s.calculate_ra_rp(planet=episode.planet)
        bound = lambda s: (not s.crashed and np.isfinite(s.r_apoapsis) and np.isfinite(s.eccentricity)
                           and s.eccentricity < 1.0)
        if not bound(a):
            return float("inf"), FAILED_SCORE
        if not bound(b):  # the exact executor itself leaves no bound orbit: nothing to compare with
            return float("nan"), 0.0
        c = correction_dv_mps(mu, a.r_periapsis, a.r_apoapsis, b.r_periapsis, b.r_apoapsis)  # the pilot's orbit to exact's
        return c, None

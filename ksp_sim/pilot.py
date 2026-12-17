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
from ksp_sim.helmsman import (BURN_DT_S, E_MIN, burn_direction, direction_from, eccentricity_vector,
                              relative_state, true_anomaly)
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

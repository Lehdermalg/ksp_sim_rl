"""Scripted controllers. They prove the simulator can fly a task before any learner is
trusted with it: if a scripted baseline cannot do it, the bug is in the physics."""

import math

import numpy as np

from ksp_sim.controls import action_to_controls, controls_to_action
from ksp_sim.environment import Environment
from ksp_sim.mathutil import wrap_pi
from ksp_sim.planet import Planet
from ksp_sim.rocket import Rocket

def scripted_action(ship: Rocket, planet: Planet, target_alt_m: float, dt: float,
                    gain: float = 3.0, radial_gain: float = 0.02, radial_cap_mps: float = 60.0,
                    deadband_mps: float = 2.0, burn_cone_deg: float = 15.0):
    """Circularisation: a velocity-matching law to get close, apsis trims to finish.

    Far from the target orbit, aim for the velocity a circular orbit would have at the
    current radius, plus a small radial rate that walks the radius towards the target.
    Thrust along the resulting delta-v. No apsis logic, no phases, and it works from any
    starting state.

    Once the orbit is bound and its periapsis is above the atmosphere, hand over to
    `trim_action`, however far the apsides are from target. The velocity law cannot finish
    the job cheaply: its radial term asks for 0.02 m/s per metre off target, so on a good
    orbit the altitude error and the orbit's own radial velocity crossed the dead-band once an
    orbit and fired a short, mostly radial burn (#18). Nor can it change an orbit that is out
    of the air cheaply or safely. The hand-over used to wait until both apsides were within
    5 km of target; from an 85 km circular orbit the velocity law first took the periapsis
    down to 62.8 km, into the atmosphere, and spent 120 m/s in 22 burns where two burns at the
    apsides cost 16.8 m/s (#38). An impulsive burn at an apsis leaves the periapsis no lower
    than the lower of itself and the target, so with the target above the atmosphere it stays
    out of the air; with finite burns it stayed above 74.1 km from those circular starts.
    """
    r_vec = ship.position_m - planet.position_m
    r = float(np.linalg.norm(r_vec))
    if r <= 0.0:
        return controls_to_action(0.0, 0.0)

    r_target = planet.radius_m + target_alt_m
    if np.isfinite(ship.r_apoapsis) and ship.r_periapsis > planet.radius_m + planet.altitude_cutoff_m:
        return trim_action(ship, planet, r_target, dt)

    v_r, v_t = float(ship.velocity_r_fi_mps[0]), float(ship.velocity_r_fi_mps[1])

    v_t_desired = math.sqrt(planet.gravitational_parameter / r)
    v_r_desired = float(np.clip(radial_gain * (r_target - r), -radial_cap_mps, radial_cap_mps))

    dv_r, dv_t = v_r_desired - v_r, v_t_desired - v_t
    dv = math.hypot(dv_r, dv_t)

    # Inside the dead-band the required delta-v is numerical noise and atan2(dv_t, dv_r)
    # points in a random direction. Chasing it makes the vehicle thrash, and a throttle of
    # even 1.5% is ~0.5 m/s^2, which quietly destroys a good orbit over a few minutes. Hold
    # prograde instead: a well-defined reference that costs nothing.
    if dv < deadband_mps:
        return controls_to_action(0.0, pitch_rate_towards(ship, prograde_angle(ship), dt))

    desired_angle = math.atan2(dv_t, dv_r)
    error = wrap_pi(desired_angle - ship.thrust_angle)
    rate_demand = pitch_rate_towards(ship, desired_angle, dt)

    # Turn first, then burn. Thrusting through a large pointing error wastes propellant in a
    # direction nobody asked for; the cosine taper alone is not a tight enough gate.
    if abs(error) > math.radians(burn_cone_deg):
        return controls_to_action(0.0, rate_demand)

    alignment = max(math.cos(error), 0.0) ** 3
    # Never ask one step for more delta-v than is missing. At dt = 1 the gain alone gave 27.8%
    # for a whole second at the end of the mission's main burn, raised the apoapsis from 75.8
    # to 83.7 km, and cost a second burn to take it back down (#22).
    accel_max = ship.current_total_thrust_n / ship.total_mass_kg if ship.total_mass_kg > 0.0 else 0.0
    step_cap = dv / (accel_max * dt) * 100.0 if accel_max > 0.0 else 100.0
    throttle = float(np.clip(min(dv * gain, step_cap), 0.0, 100.0)) * alignment
    return controls_to_action(throttle, rate_demand)


def trim_action(ship: Rocket, planet: Planet, r_target: float, dt: float,
                window_deg: float = 2.0, start_dv_mps: float = 0.1, stop_dv_mps: float = 0.02,
                cone_deg: float = 5.0, spread_s: float = 2.0):
    """Put a nearly circular orbit on target, one apsis at a time.

    Near periapsis, a prograde or retrograde burn sets the apoapsis to `r_target`; near
    apoapsis, one sets the periapsis. Along the velocity is the cheapest direction for moving
    an apsis, and about 1.2 km of apsis costs 1 m/s here. Between apsides the engine is off
    and the vehicle points the way the next burn needs, so it does not turn in the window.

    A burn starts only within `window_deg` of an apsis and for more than `start_dv_mps`, then
    runs until less than `stop_dv_mps` is left, wherever the apsis has moved. On an orbit this
    close to circular, a small burn made a little off the apsis moves the line of apsides by
    degrees; gating every step on the window turned one trim into a dozen pulses. The
    throttle spreads the delta-v over about `spread_s`, whatever the time step.

    A burn missed because the vehicle was still turning waits for the next pass of that apsis:
    since #38 the trims take over far from target, and from the periapsis of a 434 x 75 km
    orbit, pointing prograde, that costs one orbit (2648 s instead of the velocity law's 71 s)
    for 8 % less delta-v. Widening the window does not help: `dv_at` takes the current point
    as the apsis, and at 10 degrees the 120 km circular start cost 110 m/s instead of 74.

    The latch is `ship.throttle > 0`, so it also sees a burn the velocity law was making at the
    hand-over. That burn continues only if it already points within `cone_deg` of prograde or
    retrograde; on the scripted mission (dt 0.5 and 1) it is cut on the first trim step.
    """
    mu = planet.gravitational_parameter
    x = ship.position_m - planet.position_m
    v = ship.velocity_mps - planet.velocity_mps
    r = float(np.linalg.norm(x))
    inv_a = 1.0 / ship.semi_major_axis_m

    def dv_at(r_here: float) -> float:
        """Speed change at `r_here`, taken as an apsis, that puts the other apsis on target."""
        v_want = math.sqrt(mu * (2.0 / r_here - 2.0 / (r_here + r_target)))
        return v_want - math.sqrt(mu * (2.0 / r_here - inv_a))

    # true anomaly: the angle from the eccentricity vector (towards periapsis) to the position
    e_vec = ((float(v @ v) - mu / r) * x - float(x @ v) * v) / mu
    nu = math.atan2(e_vec[0] * x[1] - e_vec[1] * x[0], float(e_vec @ x))
    near_apsis = min(abs(nu), math.pi - abs(nu)) < math.radians(window_deg)
    burning = ship.throttle > 0.0

    if near_apsis or burning:
        dv = dv_at(r)
    else:  # the next apsis: apoapsis while climbing, periapsis while descending
        dv = dv_at(ship.r_apoapsis if ship.velocity_r_fi_mps[0] > 0.0 else ship.r_periapsis)
    prograde = prograde_angle(ship)
    want = prograde if dv >= 0.0 else wrap_pi(prograde + math.pi)
    rate = pitch_rate_towards(ship, want, dt)

    accel_max = ship.current_total_thrust_n / ship.total_mass_kg if ship.total_mass_kg > 0.0 else 0.0
    pointing_ok = abs(wrap_pi(want - ship.thrust_angle)) < math.radians(cone_deg)
    if ((near_apsis or burning) and abs(dv) > (stop_dv_mps if burning else start_dv_mps)
            and pointing_ok and accel_max > 0.0):
        throttle = float(np.clip(abs(dv) / (accel_max * spread_s) * 100.0, 0.0, 100.0))
        return controls_to_action(throttle, rate)
    return controls_to_action(0.0, rate)


def prograde_angle(ship: Rocket) -> float:
    """Direction of travel, expressed as an angle from local vertical."""
    v_r, v_t = float(ship.velocity_r_fi_mps[0]), float(ship.velocity_r_fi_mps[1])
    if math.hypot(v_r, v_t) < 1e-9:
        return 0.0
    return math.atan2(v_t, v_r)


def pitch_rate_towards(ship: Rocket, desired_angle: float, dt: float) -> float:
    """Normalised rate demand that turns to `desired_angle` as fast as the vehicle can stop.

    The demand is the fastest rate from which the vehicle can still brake to rest at the
    target, capped so that one step never carries it past the target. It follows
    `Rocket.command_pitch_rate` step for step: the rate changes by at most a = alpha*dt per
    step, then the angle moves by the new rate times dt. Braking from rate w then covers
    w*dt + (w - a)*dt + ... ~ w^2/(2*alpha) + w*dt/2, which gives the braking curve below.

    It replaced a proportional loop, demand = kp * error with kp = 2/s, which knew neither the
    time step nor the vehicle's authority (#22). With the heavy stack's 0.35 deg/s^2 of wheel
    authority that loop passed a 90 degree target by 33 degrees and never settled; at dt = 1
    it kept the mission's vehicle spinning at its rate limit for tens of seconds.

    The authority used is the reaction wheels' alone: it is all the vehicle is sure to keep
    next step, because cutting the throttle takes the gimbal's share away. A vehicle with no
    wheels falls back to its current authority.
    """
    error = wrap_pi(desired_angle - ship.thrust_angle)
    max_rate = max(ship.max_pitch_rate_radps, 1e-9)
    alpha = sure_pitch_accel_radps2(ship)
    rate = abs(error) / dt
    if alpha > 0.0:
        rate = min(rate, alpha * (math.sqrt(0.25 * dt * dt + 2.0 * abs(error) / alpha) - 0.5 * dt))
    return float(math.copysign(min(rate, max_rate), error) / max_rate)


def sure_pitch_accel_radps2(ship: Rocket) -> float:
    """Angular acceleration the vehicle has whatever the throttle: the reaction wheels'."""
    inertia = ship.moment_of_inertia_kgm2
    if ship.reaction_wheel_torque_nm > 0.0 and inertia > 0.0:
        return ship.reaction_wheel_torque_nm / inertia
    return ship.max_pitch_accel_radps2


def scripted_mission_action(ship: Rocket, planet: Planet, target_alt_m: float, dt: float,
                            turn_start_m: float = 1.0e3, turn_end_m: float = 45.0e3,
                            turn_shape: float = 0.6):
    """Full mission from the pad: gravity turn, coast, circularise.

    Three phases, chosen by apoapsis and altitude rather than by a timer:

    1. **Ascent** while apoapsis is below target: follow a gravity-turn profile at full
       throttle, pitching from vertical towards the horizon as altitude builds.
    2. **Coast** once apoapsis is high enough but the vehicle has not got there: engines off,
       hold prograde so drag does not tumble it.
    3. **Circularise** near apoapsis: hand over to the velocity-matching law.
    """
    a_target = planet.radius_m + target_alt_m
    alt = ship.current_alt_m
    phase = getattr(ship, "mission_phase", "ascent")

    # Phases LATCH: they only ever advance. Selecting the phase from the current altitude
    # alone flips back to "ascent" the moment altitude dips below the threshold, relighting
    # the engines at full throttle on an orbit that was already good. That burned the stage
    # dry and deorbited it -- ra/rp ended at 605/22 km with 0 m/s of dV left.
    if phase == "ascent" and np.isfinite(ship.r_apoapsis) and ship.r_apoapsis >= a_target:
        phase = "coast"
    if phase == "coast" and (alt >= 0.95 * target_alt_m or ship.velocity_r_fi_mps[0] <= 0.0):
        phase = "circularise"   # at or past apoapsis
    ship.mission_phase = phase

    if phase == "circularise":
        return scripted_action(ship, planet, target_alt_m, dt)

    if phase == "ascent":
        f = float(np.clip((alt - turn_start_m) / (turn_end_m - turn_start_m), 0.0, 1.0)) ** turn_shape
        desired = math.radians(90.0) * f
        return controls_to_action(100.0, pitch_rate_towards(ship, desired, dt))

    return controls_to_action(0.0, pitch_rate_towards(ship, prograde_angle(ship), dt))


def run_scripted_mission(dt: float = 0.5, max_steps: int = 2400, seed: int = 0,
                         record: bool = True, verbose: bool = True):
    """Surface to Kerbin low orbit with the payload. This is what the build is for."""
    env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                      dt=dt, max_steps=max_steps, seed=seed, record_table=record)
    for step in range(max_steps):
        env.step_index = step
        throttle, pitch_rate = action_to_controls(
            scripted_mission_action(env.ship, env.planet, env.target_alt_m, env.dt)
        )
        env.ship.throttle = throttle
        env.ship.command_pitch_rate(pitch_rate, env.dt)
        env.ship.make_force_iteration(dt=env.dt, planet=env.planet)
        env.calculate_current_observations()
        env.calculate_rewards()
        env.episode_rewards.append(env.step_reward)
        env.episode_cumulated_rewards += env.step_reward
        env.t = round(env.t + env.dt, 6)
        if record:
            env.add_table_row()
        if env.ship.crashed:
            env.terminated_reason = "crashed"
            break
    else:
        env.terminated_reason = "timeout"

    if verbose:
        sh = env.ship
        print(f"mission: {env.terminated_reason}, return {env.episode_cumulated_rewards:.1f}, "
              f"alt {sh.current_alt_m/1e3:.1f} km, ra/rp {sh.r_apoapsis/1e3:.1f}/{sh.r_periapsis/1e3:.1f} km, "
              f"e {sh.eccentricity:.4f}, staged {sh.staged_mass_kg/1e3:.1f} t, "
              f"dV left {sh.dv_remaining_mps(env.planet):.0f} m/s, parts {len(sh.part_list)}")
    return env


def run_scripted_episode(dt: float = 1.0, max_steps: int = 1500, seed: int = 0,
                         velocity_factor: float = 0.8, record: bool = True, verbose: bool = True,
                         throttle_override: float = None):
    env = Environment(model=None, reinforcement_learning=False, dt=dt, max_steps=max_steps,
                      seed=seed, record_table=record)
    # override the curriculum start with a fixed, hard one
    v_circ = env.planet.orbital_velocity_mps(altitude_m=env.target_alt_m)
    env.ship.position_m = np.array([env.planet.radius_m + env.target_alt_m, 0.0])
    env.ship.velocity_mps = np.array([0.0, v_circ * velocity_factor])
    # the attitude is inertial (#8): point straight up again from the new position, not from the
    # one `Environment.reset` used
    env.ship.thrust_angle = 0.0
    env.ship.calculate_properties(planet=env.planet)
    env.ship.calculate_ra_rp(planet=env.planet)
    env.calculate_current_observations()

    for step in range(max_steps):
        env.step_index = step
        action = scripted_action(env.ship, env.planet, env.target_alt_m, env.dt)
        throttle, pitch_rate = action_to_controls(action)
        if throttle_override is not None:
            throttle, pitch_rate = throttle_override, 0.0
        env.ship.throttle = throttle
        env.ship.command_pitch_rate(pitch_rate, env.dt)
        env.ship.make_force_iteration(dt=env.dt, planet=env.planet)
        env.calculate_current_observations()
        env.calculate_rewards()
        env.episode_rewards.append(env.step_reward)
        env.episode_cumulated_rewards += env.step_reward
        env.t = round(env.t + env.dt, 6)
        if record:
            env.add_table_row()
        if env.ship.crashed:
            env.terminated_reason = "crashed"
            break
    else:
        env.terminated_reason = "timeout"

    if verbose:
        s = env.ship
        print(f"scripted: {env.terminated_reason}, return {env.episode_cumulated_rewards:.1f}, "
              f"alt {s.current_alt_m/1e3:.1f} km, ra/rp {s.r_apoapsis/1e3:.1f}/{s.r_periapsis/1e3:.1f} km, "
              f"e {s.eccentricity:.4f}, dV left {s.dv_remaining_mps(env.planet):.0f} m/s")
    return env


def main(argv=None) -> int:
    """`python -m ksp_sim.baselines [circularise|mission] ...`: fly a scripted baseline and
    print where it ended up. Exit code 1 if the vehicle crashed."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m ksp_sim.baselines", description=main.__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    c = sub.add_parser("circularise", help="start near 75 km and circularise")
    c.add_argument("--velocity-factor", type=float, default=0.8, help="start speed / circular speed")
    c.add_argument("--steps", type=int, default=900)
    c.add_argument("--dt", type=float, default=1.0)
    m = sub.add_parser("mission", help="launch from the pad to low Kerbin orbit")
    m.add_argument("--steps", type=int, default=5000)
    m.add_argument("--dt", type=float, default=0.5)
    for p in (c, m):
        p.add_argument("--plot", action="store_true", help="show the trajectory (needs the viz extra)")
    args = parser.parse_args(argv)

    if args.task == "circularise":
        env = run_scripted_episode(dt=args.dt, max_steps=args.steps,
                                   velocity_factor=args.velocity_factor, record=args.plot)
    else:
        env = run_scripted_mission(dt=args.dt, max_steps=args.steps, record=args.plot)
    if args.plot:
        env.plot_graphs()
    return 1 if env.ship.crashed else 0


if __name__ == "__main__":
    raise SystemExit(main())

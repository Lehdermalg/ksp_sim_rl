"""Scripted controllers. They prove the simulator can fly a task before any learner is
trusted with it: if a scripted baseline cannot do it, the bug is in the physics."""

import math

import numpy as np

from ksp_sim.controls import action_to_controls, controls_to_action
from ksp_sim.environment import Environment
from ksp_sim.mathutil import wrap_pi
from ksp_sim.planet import Planet
from ksp_sim.rocket import Rocket

def scripted_action(ship: Rocket, planet: Planet, target_alt_m: float,
                    gain: float = 3.0, radial_gain: float = 0.02, radial_cap_mps: float = 60.0,
                    deadband_mps: float = 2.0, pitch_kp: float = 2.0,
                    burn_cone_deg: float = 15.0):
    """Velocity-matching circularisation law.

    Aim for the velocity a circular orbit would have at the current radius, plus a small
    radial rate that walks the radius towards the target. Thrust along the resulting
    delta-v. No apsis logic, no phases, and it works from any starting state.
    """
    r_vec = ship.position_m - planet.position_m
    r = float(np.linalg.norm(r_vec))
    if r <= 0.0:
        return controls_to_action(0.0, 0.0)

    r_target = planet.radius_m + target_alt_m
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
        return controls_to_action(0.0, pitch_rate_towards(ship, prograde_angle(ship), kp=pitch_kp))

    # attitude loop: proportional on the pointing error, output is a RATE demand
    desired_angle = math.atan2(dv_t, dv_r)
    error = wrap_pi(desired_angle - ship.thrust_angle)
    rate_demand = float(np.clip(pitch_kp * error / max(ship.max_pitch_rate_radps, 1e-9), -1.0, 1.0))

    # Turn first, then burn. Thrusting through a large pointing error wastes propellant in a
    # direction nobody asked for; the cosine taper alone is not a tight enough gate.
    if abs(error) > math.radians(burn_cone_deg):
        return controls_to_action(0.0, rate_demand)

    alignment = max(math.cos(error), 0.0) ** 3
    throttle = float(np.clip(dv * gain, 0.0, 100.0)) * alignment
    return controls_to_action(throttle, rate_demand)


def prograde_angle(ship: Rocket) -> float:
    """Direction of travel, expressed as an angle from local vertical."""
    v_r, v_t = float(ship.velocity_r_fi_mps[0]), float(ship.velocity_r_fi_mps[1])
    if math.hypot(v_r, v_t) < 1e-9:
        return 0.0
    return math.atan2(v_t, v_r)


def pitch_rate_towards(ship: Rocket, desired_angle: float, kp: float = 2.0) -> float:
    error = wrap_pi(desired_angle - ship.thrust_angle)
    return float(np.clip(kp * error / max(ship.max_pitch_rate_radps, 1e-9), -1.0, 1.0))


def scripted_mission_action(ship: Rocket, planet: Planet, target_alt_m: float,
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
        return scripted_action(ship, planet, target_alt_m)

    if phase == "ascent":
        f = float(np.clip((alt - turn_start_m) / (turn_end_m - turn_start_m), 0.0, 1.0)) ** turn_shape
        desired = math.radians(90.0) * f
        return controls_to_action(100.0, pitch_rate_towards(ship, desired))

    return controls_to_action(0.0, pitch_rate_towards(ship, prograde_angle(ship)))


def run_scripted_mission(dt: float = 0.5, max_steps: int = 2400, seed: int = 0,
                         record: bool = True, verbose: bool = True):
    """Surface to Kerbin low orbit with the payload. This is what the build is for."""
    env = Environment(model=None, reinforcement_learning=False, going_to_orbit=True,
                      dt=dt, max_steps=max_steps, seed=seed, record_table=record)
    for step in range(max_steps):
        env.step_index = step
        throttle, pitch_rate = action_to_controls(
            scripted_mission_action(env.ship, env.planet, env.target_alt_m)
        )
        env.ship.throttle = throttle
        env.ship.command_pitch_rate(pitch_rate, env.dt)
        env.ship.make_force_iteration(dt=env.dt, planet=env.planet)
        env.calculate_current_observations()
        env.calculate_rewards()
        env.episode_rewards.append(env.step_reward)
        env.episode_cumulated_rewards += env.step_reward
        env.t = round(env.t + env.dt, 6)
        if record and step % max(1, int(round(5.0 / env.dt))) == 0:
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
    env.ship.calculate_properties(planet=env.planet)
    env.ship.calculate_ra_rp(planet=env.planet)
    env.calculate_current_observations()

    for step in range(max_steps):
        env.step_index = step
        action = scripted_action(env.ship, env.planet, env.target_alt_m)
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
        if record and step % max(1, int(round(5.0 / env.dt))) == 0:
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

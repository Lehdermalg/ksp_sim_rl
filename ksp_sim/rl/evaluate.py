"""Evaluate a trained policy deterministically (sigma = 0), past the training horizon.

    python -m ksp_sim.rl.evaluate runs/repro-01                       # latest weights
    python -m ksp_sim.rl.evaluate runs/repro-01 --weights checkpoints/cp-0280.weights.h5 --plot

It answers the questions the training curve cannot:

- Is the orbit **held** after the training horizon, or does it decay or escape?
- Is it held **with the engines off**, or by station-keeping on the throttle? The reward cannot
  tell those apart (orbital quality and fuel trade off almost exactly), so the throttle trace
  and the dV left are reported separately.
- Does it work across the **hardest** start distribution, not only the one the curriculum
  happened to be on?
- Is the orbit **on target**, or only stable? Gate 0a (`ROADMAP.md`) needs both apsides within
  `band_km` of the target altitude; a stable orbit at 150 km is not a success (#36).
- What did it **cost**? `dv_spent_mps` is the thrust acceleration the integrator applied,
  summed over the episode (`Rocket.dv_spent_mps`, #42). Gate 0a reports it next to the count.
  `dv_left_mps` answers a different question, how much is left, and a difference of two
  `dv_left_mps` values undercounts any flight that drops parts.

Writes `eval-<weights>.json` (with `--start config`, `eval-<weights>-fixed-start.json`) into
the run directory, and with `--plot` the first episode's flight figure as
`eval-<weights>-episode0.png`.
"""

import argparse
import json
import math
import os
import warnings

import numpy as np

from ksp_sim.controls import action_to_controls
from ksp_sim.environment import Environment
from ksp_sim.rl.config import TrainConfig

HARDEST = 1.0e6  # a progress signal past the top of the curriculum: full start distribution


def is_stable_orbit(ship, planet) -> bool:
    """Bound (e < 1, so the apoapsis is finite) with the whole orbit above the atmosphere, and
    not crashed. An escape trajectory also has a finite periapsis above the atmosphere: the
    eccentricity check is what rules it out."""
    return bool(
        not ship.crashed
        and np.isfinite(ship.eccentricity) and ship.eccentricity < 1.0
        and np.isfinite(ship.r_apoapsis)
        and np.isfinite(ship.r_periapsis)
        and ship.r_periapsis > planet.radius_m + planet.altitude_cutoff_m
    )


def is_on_target(ship, planet, target_alt_m: float, band_m: float = 5.0e3) -> bool:
    """Gate 0a's criterion (`ROADMAP.md`): a stable orbit with both apsides within `band_m` of
    the target altitude. `is_stable_orbit` alone also accepts an orbit far above the target:
    taper seed 2 in #27 flew 8/8 "stable" orbits at 119-200 km periapsis (#36)."""
    if not is_stable_orbit(ship, planet):
        return False
    r_target = planet.radius_m + target_alt_m
    return bool(abs(ship.r_apoapsis - r_target) <= band_m and abs(ship.r_periapsis - r_target) <= band_m)


def save_flight_figure(env, run_dir: str, weights: str) -> str:
    """Write the recorded episode's flight figure into the run directory and return its path.
    Saving makes `--plot` useful headless, where `plt.show()` does nothing; in a notebook the
    figure is shown as well."""
    import matplotlib.pyplot as plt

    fig = env.plot_graphs(show=False)
    path = os.path.join(run_dir, f"eval-{_weights_name(weights)}-episode0.png")
    fig.savefig(path, dpi=80, bbox_inches="tight")
    with warnings.catch_warnings():   # headless backends say they cannot show: expected here
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
        plt.show()
    plt.close(fig)
    return path


def _spread(values) -> dict:
    return {"min": round(float(np.min(values)), 1), "median": round(float(np.median(values)), 1),
            "max": round(float(np.max(values)), 1)}


def _weights_name(weights: str) -> str:
    return os.path.basename(weights).replace(".weights.h5", "")


def evaluate(run_dir: str, weights: str = None, episodes: int = 8, max_steps: int = 4000,
             seed: int = 424242, plot: bool = False, band_km: float = 5.0,
             start: str = "hardest") -> dict:
    """`start` is "hardest", the full curriculum start distribution, or "config", the run's
    fixed start (`start_alt_m`). At sigma 0 a fixed start flies the same episode every time,
    so one episode says all there is."""
    from ksp_sim.rl.model import build_model

    config = TrainConfig.load(os.path.join(run_dir, "config.json"))
    if start == "config":
        if config.start_alt_m is None:
            raise ValueError(f"{run_dir} was trained without a fixed start; use start='hardest'")
        start_kwargs = {"start_alt_m": config.start_alt_m,
                        "start_other_apsis_alt_m": config.start_other_apsis_alt_m}
        start_distribution = (f"fixed: {config.start_alt_m / 1e3:g} km, other apsis "
                              f"{'circular' if config.start_other_apsis_alt_m is None else f'{config.start_other_apsis_alt_m / 1e3:g} km'}")
    elif start == "hardest":
        start_kwargs, start_distribution = {}, "hardest curriculum level"
    else:
        raise ValueError(f"start must be 'hardest' or 'config', not {start!r}")
    weights = weights or "latest.weights.h5"
    model = build_model(hidden=config.hidden, layers=config.layers)
    model.load_weights(os.path.join(run_dir, weights))

    episodes_out = []
    for k in range(episodes):
        env = Environment(model=model, reinforcement_learning=True, dt=config.dt, max_steps=max_steps,
                          progress_signal=HARDEST, sigma=0.0, seed=seed + k, record_table=plot and k == 0,
                          reward_k_scale=config.reward_k_scale, **start_kwargs)
        ship, planet = env.ship, env.planet
        v_circ0 = planet.orbital_velocity_mps(altitude_m=ship.current_alt_m)
        start_vf = ship.norm_velocity_mps / v_circ0
        env.simulate_flight()

        throttle = np.array([action_to_controls(a)[0] for a in env.episode_actions])
        second_half = throttle[len(throttle) // 2:]
        n = max(len(env.episode_rewards), 1)
        stable = is_stable_orbit(ship, planet)
        episodes_out.append({
            "seed": seed + k,
            "start_velocity_factor": round(float(start_vf), 4),
            "outcome": env.terminated_reason,
            "steps": n,
            "reward_per_step": round(float(env.episode_cumulated_rewards) / n, 4),
            "final_alt_km": round(float(ship.current_alt_m) / 1e3, 2),
            "apoapsis_km": round(float(ship.r_apoapsis) / 1e3, 2) if math.isfinite(ship.r_apoapsis) else None,
            "periapsis_km": round(float(ship.r_periapsis) / 1e3, 2) if math.isfinite(ship.r_periapsis) else None,
            "eccentricity": round(float(ship.eccentricity), 5),
            "stable_orbit": bool(stable),
            "on_target": is_on_target(ship, planet, env.target_alt_m, band_km * 1e3),
            "dv_spent_mps": round(float(ship.dv_spent_mps), 1),
            "dv_left_mps": round(float(ship.dv_remaining_mps(planet)), 1),
            "throttle_on_fraction_second_half": round(float(np.mean(second_half > 0.0)), 4) if len(second_half) else None,
        })
        if plot and k == 0:
            figure = save_flight_figure(env, run_dir, weights)

    summary = {
        "run_dir": run_dir,
        "weights": weights,
        "episodes": episodes,
        "max_steps": max_steps,
        "dt": config.dt,
        "sigma": 0.0,
        "start_distribution": start_distribution,
        "reward_k_scale": config.reward_k_scale,
        "target_alt_km": round(float(env.target_alt_m) / 1e3, 3),
        "band_km": band_km,
        "stable_orbits": sum(e["stable_orbit"] for e in episodes_out),
        "on_target_orbits": sum(e["on_target"] for e in episodes_out),
        "mean_reward_per_step": round(float(np.mean([e["reward_per_step"] for e in episodes_out])), 4),
        "mean_dv_left_mps": round(float(np.mean([e["dv_left_mps"] for e in episodes_out])), 1),
        "dv_spent_mps": _spread([e["dv_spent_mps"] for e in episodes_out]),
        "per_episode": episodes_out,
    }
    if plot:
        summary["figure"] = figure
    suffix = "" if start == "hardest" else "-fixed-start"
    out = os.path.join(run_dir, f"eval-{_weights_name(weights)}{suffix}.json")
    json.dump(summary, open(out, "w"), indent=2)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ksp_sim.rl.evaluate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--weights", help="path inside the run dir (default latest.weights.h5)")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=424242)
    p.add_argument("--band-km", type=float, default=5.0,
                   help="on target: both apsides within this of the target altitude (Gate 0a: 5)")
    p.add_argument("--start", choices=["hardest", "config"], default="hardest",
                   help="hardest: the full start distribution; config: the run's fixed start")
    p.add_argument("--plot", action="store_true",
                   help="save the first episode's flight figure into the run dir (needs the viz extra)")
    args = p.parse_args(argv)
    s = evaluate(args.run_dir, args.weights, args.episodes, args.max_steps, args.seed, args.plot,
                 args.band_km, args.start)

    print(f"{s['stable_orbits']}/{s['episodes']} stable orbits, {s['on_target_orbits']}/{s['episodes']} "
          f"on target (both apsides within {s['band_km']:g} km of {s['target_alt_km']:g} km) "
          f"after {s['max_steps']} steps from {s['start_distribution']}; dV spent {s['dv_spent_mps']['min']}/{s['dv_spent_mps']['median']}/"
          f"{s['dv_spent_mps']['max']} m/s (min/median/max), "
          f"mean reward/step {s['mean_reward_per_step']}, mean dV left {s['mean_dv_left_mps']} m/s")
    for e in s["per_episode"]:
        mark = "on target" if e["on_target"] else ("stable" if e["stable_orbit"] else "-")
        print(f"  start {e['start_velocity_factor']:.3f} v_circ | {e['outcome']:8s} | {mark:9s} | ra/rp "
              f"{e['apoapsis_km']}/{e['periapsis_km']} km | e {e['eccentricity']:.4f} | dV spent {e['dv_spent_mps']} "
              f"left {e['dv_left_mps']} "
              f"| throttle on {e['throttle_on_fraction_second_half']} of 2nd half")
    if "figure" in s:
        print(f"flight figure: {s['figure']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Diagnose one Gate 0a evaluation start that no policy puts on target (#97, chain C5).

    cd <tree> && PYTHONPATH=. python tools/diagnose_start.py --runs <runs dir> --out <file.json>

No training. Five steps, as #97 lists them:

1. feasibility: the scripted helmsman on the start, both coasts, every burn and orbit;
2. the reward table (`HelmsmanEpisode.reward`, `dv`) along the scripted path (A), along path B
   (prograde at the apoapsis to put the periapsis at 75 km, then retrograde at the periapsis) and
   a path B variant that raises the periapsis to 71 km only; then the right retrograde order from
   those mid-path orbits with Gaussian noise on the action numbers, scored stopping right after
   the burn and with the scripted helmsman finishing;
3. coverage: the start states the σ arm's training drew (its own episode seeds), by class of
   start apoapsis, and the arm's policies (σ 0) flown on a sample of each class;
4. the policies' own orders on the start, decision by decision;
5. the probe: a forced first order (path A's or path B's), then the policy;
6. the direction census: every order of 1 m/s or more that the policies give on a sample of the
   arm's own training starts, by burn angle (0 prograde, +-180 retrograde, + radially out).

"Stopping now" is scored on a copy of the episode, ended there (`finish`: an unstable orbit
coasts to 4000 s), so the episode itself flies on unchanged.
"""
import argparse
import copy
import json
import math
import os
import sys

import numpy as np

import ksp_sim
from ksp_sim.environment import is_stable_orbit
from ksp_sim.helmsman import (DV_COST_PER_MPS, CRASH_REWARD, _apsis_burn, decode, dv_to_target_mps,
                              dv_to_target_score, dv_two_burn_mps, encode, fly, scripted_order, true_anomaly)
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode, policy_forward

# L5: the package must come from this tree, not from an installed copy
assert os.path.realpath(ksp_sim.__file__).startswith(os.path.realpath(os.getcwd())), ksp_sim.__file__

FLAGS = dict(reward="dv", dv_encoding="squared", decisions_max=10)  # the σ arm's (link 10)
ARM = "helm-sig-s{}"
SIGMAS = (0.05, 0.03, 0.01)
BELT_KM = (0, 1, 2, 3, 4, 5)  # the belt arm's candidate widths (#97, the owner's next arm)
EDGE_KM = 70.0
CLASSES = (("apo < 80", lambda a, p: a < 80.0), ("apo 80-105", lambda a, p: 80.0 <= a < 105.0),
           ("apo >= 105", lambda a, p: a >= 105.0), ("peri < 70 and apo >= 105", lambda a, p: p < 70.0 and a >= 105.0))


def km(x, R):
    return round((float(x) - R) / 1e3, 2) if np.isfinite(x) else None


def belt_multiplier(stable, peri_km, w_km):
    """The belt (the reviewing session's reading of the owner's arm): 1 when stable, falling
    linearly below the atmosphere's edge to 0.5 at EDGE_KM - w; w = 0 is today's halving."""
    if stable:
        return 1.0
    if w_km == 0 or peri_km is None or not math.isfinite(peri_km):
        return 0.5
    return max(0.5, min(1.0, 1.0 - 0.5 * (EDGE_KM - peri_km) / w_km))


def belt_rewards(ep):
    """`HelmsmanEpisode.reward` (`dv`) with the halving replaced by the belt, for each width.
    Width 0 must equal the code's own reward."""
    s, pl = ep.ship, ep.planet
    if s.crashed:
        out = {w: CRASH_REWARD for w in BELT_KM}
    else:
        orb = dv_to_target_score(dv_to_target_mps(s, pl, ep.target_alt_m))
        peri = (s.r_periapsis - pl.radius_m) / 1e3 if np.isfinite(s.r_periapsis) else None
        stable = is_stable_orbit(s, pl)
        out = {w: orb * belt_multiplier(stable, peri, w) - DV_COST_PER_MPS * s.dv_spent_mps for w in BELT_KM}
    assert abs(out[0] - ep.reward()) < 1e-12, (out[0], ep.reward())
    return {f"w{w}": round(v, 4) for w, v in out.items()}


def nominal_belt_table(planet, target_alt_m=75.0e3):
    """The belt on nominal orbits (apoapsis x periapsis, km), as the reviewing session tabulated
    them: the code's own Δv-to-target and score, no Δv spent, no coast to 4000 s."""
    R, mu = planet.radius_m, planet.gravitational_parameter
    rows = {}
    for apo, peri in ((118, 71), (100, 69), (80, 69), (100, 67), (76, 72), (75, 68), (75, 65), (118.39, 64.61),
                      (118, 75)):
        ra, rp, rt = R + apo * 1e3, R + peri * 1e3, R + target_alt_m
        dv = min(min(dv_two_burn_mps(mu, rp, ra, rt, at) for at in (rp, ra)), 1000.0)
        orb = dv_to_target_score(dv)
        rows[f"{apo} x {peri}"] = {"dv_to_target_mps": round(dv, 2),
                                   **{f"w{w}": round(orb * belt_multiplier(peri > EDGE_KM, peri, w), 3) for w in BELT_KM}}
    return rows


def orbit(ep):
    R = ep.planet.radius_m
    return {"apo_km": km(ep.ship.r_apoapsis, R), "peri_km": km(ep.ship.r_periapsis, R)}


def deg_from_periapsis(nu):
    return None if not np.isfinite(nu) else round(((math.degrees(nu) + 180.0) % 360.0) - 180.0, 2)


def instrument(ep):
    """Record, for each burn, its start time, true anomaly and altitude."""
    ep.burn_log = []
    original = ep.burn

    def burn(dv_mps, angle_rad):
        nu = true_anomaly(ep.ship, ep.planet)
        rec = {"t_s": round(ep.t, 1), "nu_from_periapsis_deg": deg_from_periapsis(nu),
               "alt_km": round(ep.ship.current_alt_m / 1e3, 2), "angle_deg": round(math.degrees(angle_rad), 1),
               "ordered_mps": round(dv_mps, 2)}
        delivered = original(dv_mps, angle_rad)
        rec["delivered_mps"] = round(delivered, 2)
        rec.update(orbit(ep))
        ep.burn_log.append(rec)
        return delivered
    ep.burn = burn
    return ep


def clone(ep):
    """A copy that flies on its own. `deepcopy` doesn't copy functions, so an instrumented `burn`
    would still fly the original episode: the copy drops it and uses the class's method."""
    c = copy.deepcopy(ep)
    c.__dict__.pop("burn", None)
    return c


def stop_now(ep):
    """The reward and outcome if the episode ended here."""
    c = clone(ep)
    r = c.finish()
    return {"reward": round(r, 4), "outcome": c.outcome, **orbit(c), "belt": belt_rewards(c)}


def finish_scripted(ep):
    c = clone(ep)
    fly(c, scripted_order)
    return {"reward": round(c.reward(), 4), "outcome": c.outcome, **orbit(c), "decisions": c.decisions,
            "belt": belt_rewards(c)}


def start_ep(seed, coast):
    return instrument(new_episode("hardest", seed, coast=coast, **FLAGS))


def step1_feasibility(seed):
    out = {}
    for coast in ("verlet", "kepler"):
        ep = start_ep(seed, coast)
        stops = [{"before_decision": 1, **stop_now(ep)}]
        while not ep.done:
            ep.step(scripted_order(ep))
            if not ep.done:
                stops.append({"before_decision": ep.decisions + 1, **stop_now(ep)})
        out[coast] = {"outcome": ep.outcome, "reward": round(ep.reward(), 4), "decisions": ep.decisions,
                      "ended_by": ep.ended_by, "dv_spent_mps": round(ep.ship.dv_spent_mps, 2), **orbit(ep),
                      "burns": ep.burn_log, "stop_values": stops}
    return out


def path_b(seed, coast, peri_km):
    """Prograde at the apoapsis to put the periapsis at `peri_km`; returns the episode there."""
    ep = start_ep(seed, coast)
    r_other = ep.planet.radius_m + peri_km * 1e3
    ep.step(encode(_apsis_burn(ep.ship, ep.planet, True, r_other), ep.dv_encoding, ep.done_output,
                   ep.direction_encoding))
    return ep


def perturbed(ep, sigma, rng, n, u0_only=False):
    """The right next order (the scripted helmsman's) with Gaussian noise on the action numbers,
    flown on copies of `ep`; each scored stopping right after, and with the scripted finish."""
    u = scripted_order(ep)
    rows = []
    for _ in range(n):
        noise = sigma * rng.standard_normal(u.shape)
        if u0_only:
            noise[1:] = 0.0
        c = clone(ep)
        c.step(np.clip(u + noise, 0.0, 1.0))  # what `sample_action` does
        after = orbit(c)
        stop = stop_now(c) if not c.done else {"reward": round(c.reward(), 4), "outcome": c.outcome, **orbit(c),
                                               "belt": belt_rewards(c)}
        fin = finish_scripted(c) if not c.done else stop
        rows.append({"after": after, "stop": stop, "scripted_finish": fin})
    peri = [r["after"]["peri_km"] for r in rows]
    return {"order": [round(float(x), 4) for x in u], "draws": n,
            "crossed_70km_after_burn": sum(p is not None and p < 70.0 for p in peri),
            "stop_decaying": sum(r["stop"]["outcome"] == "decaying" for r in rows),
            "stop_crashed": sum(r["stop"]["outcome"] == "crashed" for r in rows),
            "stop_mean_reward": round(float(np.mean([r["stop"]["reward"] for r in rows])), 4),
            "stop_mean_reward_belt": {f"w{w}": round(float(np.mean([r["stop"]["belt"][f"w{w}"] for r in rows])), 4)
                                      for w in BELT_KM},
            "finish_on_target": sum(r["scripted_finish"]["outcome"] == "on_target" for r in rows),
            "finish_mean_reward": round(float(np.mean([r["scripted_finish"]["reward"] for r in rows])), 4),
            "peri_after_km": [min(p for p in peri if p is not None), float(np.median([p for p in peri if p is not None])),
                              max(p for p in peri if p is not None)]}


def step2_reward_table(seed, coast, policies, n):
    table = {}
    a = start_ep(seed, coast)
    table["start, stop now"] = stop_now(a)
    a.step(scripted_order(a))
    table["path A after burn 1 (retrograde now), stop"] = stop_now(a)
    table["path A, scripted finish"] = finish_scripted(a)
    mids = {}
    for peri in (75.0, 71.0):
        b = path_b(seed, coast, peri)
        mids[peri] = b
        table[f"path B after burn 1 (periapsis to {peri:.0f} km), stop"] = stop_now(b)
        b2 = clone(b)
        b2.step(scripted_order(b2))
        table[f"path B ({peri:.0f}) after the retrograde burn at periapsis, stop"] = stop_now(b2)
        table[f"path B ({peri:.0f}), scripted finish"] = finish_scripted(b)
    for s, model in policies.items():
        ep = new_episode("hardest", seed, coast=coast, **FLAGS)
        fly_policy(model, ep)
        table[f"arm seed {s} end state"] = {"reward": round(ep.reward(), 4), "outcome": ep.outcome, **orbit(ep),
                                            "belt": belt_rewards(ep)}
    rng = np.random.default_rng(97)
    pert = {}
    for peri, b in mids.items():
        for sigma in SIGMAS:
            pert[f"from {peri:.0f} km periapsis, sigma {sigma}, all three"] = perturbed(b, sigma, rng, n)
            pert[f"from {peri:.0f} km periapsis, sigma {sigma}, u0 only"] = perturbed(b, sigma, rng, n, u0_only=True)
    return {"coast": coast, "table": table, "perturbed": pert, "nominal_belt": nominal_belt_table(a.planet)}


def fly_policy(model, ep, forced=None, log=None):
    """σ 0, as `evaluate` flies; `forced` is a first action to take instead of the policy's."""
    first = True
    while not ep.done:
        if first and forced is not None:
            u = np.asarray(forced, dtype=float)
        else:
            mu, _ = policy_forward(model, ep.observe())
            u = np.clip(mu, 0.0, 1.0)
        if log is not None:
            b = decode(u, ep.dv_encoding, ep.done_output, ep.direction_encoding)
            log.append({"u": [round(float(x), 4) for x in u], "forced": first and forced is not None,
                        "nu_deg": round(math.degrees(b.true_anomaly_rad), 1), "dv_mps": round(b.dv_mps, 2),
                        "angle_deg": round(math.degrees(b.angle_rad), 1), "done": b.done, **orbit(ep)})
        ep.step(u)
        first = False
    return ep


def step3_coverage(runs, policies, coast, per_class, seeds=range(1, 9)):
    counts = {name: 0 for name, _ in CLASSES}
    members = {name: [] for name, _ in CLASSES}
    total = 0
    for s in seeds:
        cfg = json.load(open(os.path.join(runs, ARM.format(s), "config.json")))
        for epoch in range(cfg["epochs"]):
            for k in range(cfg["episodes_per_epoch"]):
                env_seed = cfg["env_seed"] + 1000 * epoch + k
                ep = new_episode("hardest", env_seed, **FLAGS)
                R = ep.planet.radius_m
                a, p = (ep.ship.r_apoapsis - R) / 1e3, (ep.ship.r_periapsis - R) / 1e3
                total += 1
                for name, test in CLASSES:
                    if test(a, p):
                        counts[name] += 1
                        members[name].append(env_seed)
    rng = np.random.default_rng(424249)
    flown = {}
    for name, seeds_in in members.items():
        sample = sorted(rng.choice(seeds_in, size=min(per_class, len(seeds_in)), replace=False).tolist())
        flown[name] = {"starts": len(sample)}
        for s, model in policies.items():
            outs = [fly_policy(model, new_episode("hardest", int(x), coast=coast, **FLAGS)).outcome for x in sample]
            flown[name][f"seed {s} on target"] = outs.count("on_target")
            flown[name][f"seed {s} stable"] = outs.count("on_target") + outs.count("stable")
    return {"training_starts": total, "class_counts": counts,
            "class_share": {k: round(v / total, 4) for k, v in counts.items()}, "coast": coast, "flown": flown}


def step4_orders(seed, coast, policies):
    out = {}
    for s, model in policies.items():
        log = []
        ep = instrument(new_episode("hardest", seed, coast=coast, **FLAGS))
        fly_policy(model, ep, log=log)
        retro = [d for d in log if d["dv_mps"] >= 5.0 and abs(d["angle_deg"]) > 90.0]
        out[f"seed {s}"] = {"decisions": log, "burns": ep.burn_log, "outcome": ep.outcome, **orbit(ep),
                            "ended_by": ep.ended_by, "retrograde_orders_ge_5mps": len(retro)}
    return out


def step5_probe(seed, coast, policies):
    out = {}
    for label in ("a: path A first burn (retrograde now)", "b: path B first burn (periapsis to 75 km)"):
        out[label] = {}
        for s, model in policies.items():
            ep = instrument(new_episode("hardest", seed, coast=coast, **FLAGS))
            if label.startswith("a"):
                forced = scripted_order(ep)
            else:
                forced = encode(_apsis_burn(ep.ship, ep.planet, True, ep.planet.radius_m + 75e3),
                                ep.dv_encoding, ep.done_output, ep.direction_encoding)
            log = []
            fly_policy(model, ep, forced=forced, log=log)
            out[label][f"seed {s}"] = {"outcome": ep.outcome, **orbit(ep), "ended_by": ep.ended_by,
                                       "decisions": log, "burns": ep.burn_log}
    return out


def step6_directions(runs, policies, coast, n_starts):
    cfg = json.load(open(os.path.join(runs, ARM.format(1), "config.json")))
    rng = np.random.default_rng(7)
    seeds = (cfg["env_seed"] + 1000 * rng.integers(0, cfg["epochs"], n_starts)
             + rng.integers(0, cfg["episodes_per_epoch"], n_starts))
    out = {"starts": n_starts, "from": "seed 1's training draws"}
    for s, model in policies.items():
        angles = []
        for x in seeds:
            log = []
            fly_policy(model, new_episode("hardest", int(x), coast=coast, **FLAGS), log=log)
            angles += [o["angle_deg"] for o in log if o["dv_mps"] >= 1.0]
        a = np.array(angles)
        out[f"seed {s}"] = {"orders_ge_1mps": len(a), "angle_min_median_max_deg": [float(a.min()), float(np.median(a)),
                                                                                  float(a.max())],
                            "retrograde_abs_gt_90": int((np.abs(a) > 90.0).sum()), "radial_in_side_lt_0": int((a < 0.0).sum())}
    return out


def load_policies(runs, seeds):
    from ksp_sim.rl import model as rl_model
    from ksp_sim.helmsman import action_dim, obs_dim
    out = {}
    for s in seeds:
        d = os.path.join(runs, ARM.format(s))
        cfg = json.load(open(os.path.join(d, "config.json")))
        assert (cfg["reward"], cfg["dv_encoding"], cfg["decisions_max"]) == (FLAGS["reward"], FLAGS["dv_encoding"],
                                                                           FLAGS["decisions_max"]), cfg
        m = rl_model.build_model(obs_dim=obs_dim(cfg.get("observe_clock", False)), hidden=cfg["hidden"],
                                 layers=cfg["layers"], action_dim=action_dim(cfg.get("done_output", False),
                                                                             cfg.get("direction_encoding", "angle")))
        m.load_weights(os.path.join(d, "latest.weights.h5"))
        out[s] = m
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", required=True, help="the directory holding helm-sig-s1..8")
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, default=EVAL_SEED + 7, help="the evaluation seed (default 424249)")
    p.add_argument("--draws", type=int, default=200)
    p.add_argument("--per-class", type=int, default=64)
    p.add_argument("--coast", default="kepler", help="for the policies' flights: the arm trained on kepler")
    p.add_argument("--steps", default="1,2,3,4,5,6")
    p.add_argument("--census-starts", type=int, default=200)
    args = p.parse_args(argv)
    steps = set(args.steps.split(","))
    policies = load_policies(args.runs, (1, 2, 3)) if steps & {"2", "3", "4", "5", "6"} else {}
    out = {"start": args.start, "flags": FLAGS}
    if "1" in steps:
        out["1_feasibility"] = step1_feasibility(args.start)
    if "2" in steps:
        out["2_reward_table"] = step2_reward_table(args.start, args.coast, policies, args.draws)
    if "4" in steps:
        out["4_orders"] = step4_orders(args.start, args.coast, policies)
    if "5" in steps:
        out["5_probe"] = step5_probe(args.start, args.coast, policies)
    if "6" in steps:
        out["6_directions"] = step6_directions(args.runs, policies, args.coast, args.census_starts)
    if "3" in steps:
        out["3_coverage"] = step3_coverage(args.runs, policies, args.coast, args.per_class)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())

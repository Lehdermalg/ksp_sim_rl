"""The class evaluation of the direction arm (#99, C5 link 11): a trained helmsman flown on 64
fixed starts whose apoapsis begins at 105 km or above, the class that needs one large retrograde
burn, and the direction census of its orders.

    cd <tree> && PYTHONPATH=. python tools/evaluate_class.py <run dir> [<run dir> ...]

For each run directory it writes `eval-class-apo105.json` there:

- `class`: the 64 starts below (`CLASS_SEEDS`), flown as `evaluate` flies Gate 0a (the policy's
  mean action, σ 0, judged at 4000 s), on the run's own coast; on target, stable, and every
  episode;
- `cross_check`: the same weights on the other coast, when the run trained on `kepler` (the
  training-coast protocol): counts under each, and the episodes whose outcome differs;
- `census`: every order of 1 m/s or more on the class starts and on Gate 0a's 8 starts
  (424242-424249), by burn angle from the velocity (0 prograde, +-180 retrograde, + radially
  out): how many, how many retrograde (|angle| > 90 degrees), and how many radially in (< 0).

The starts are fixed before the arm's runs: the first 64 environment seeds from 2,000,000 up whose
hardest-start draw has its apoapsis at 105 km or more. That range is disjoint from every training
seed of the C5 arms (env seed = seed x 100000 + 1000 x epoch + episode, at most 1,099,063 for
seeds 1-8) and from Gate 0a's 424242-424249. `test_class_seeds_are_the_named_ones` re-derives them.
"""
import json
import math
import os
import sys

import numpy as np

import ksp_sim
from ksp_sim.helmsman import action_dim, decode, obs_dim
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode, policy_forward

# L5: the package must come from this tree, not from an installed copy
assert os.path.realpath(ksp_sim.__file__).startswith(os.path.realpath(os.getcwd())), ksp_sim.__file__

CLASS_APO_KM = 105.0
CLASS_FROM = 2_000_000
CLASS_SEEDS = (
    2000101, 2000133, 2000138, 2000147, 2000154, 2000212, 2000220, 2000241, 2000246, 2000260, 2000316,
    2000341, 2000342, 2000348, 2000355, 2000395, 2000406, 2000417, 2000475, 2000519, 2000568, 2000588,
    2000592, 2000595, 2000615, 2000617, 2000635, 2000661, 2000665, 2000683, 2000685, 2000698, 2000752,
    2000764, 2000804, 2000807, 2000822, 2000823, 2000906, 2000908, 2000924, 2000927, 2000964, 2000973,
    2000982, 2001030, 2001045, 2001127, 2001132, 2001160, 2001165, 2001197, 2001216, 2001224, 2001227,
    2001287, 2001299, 2001324, 2001328, 2001340, 2001358, 2001399, 2001436, 2001440,
)
OUT_NAME = "eval-class-apo105.json"


def find_class_seeds(n=64):
    """The first `n` seeds from CLASS_FROM up whose start apoapsis is at least CLASS_APO_KM."""
    seeds, x = [], CLASS_FROM
    while len(seeds) < n:
        ep = new_episode("hardest", x)
        if (ep.ship.r_apoapsis - ep.planet.radius_m) / 1e3 >= CLASS_APO_KM:
            seeds.append(x)
        x += 1
    return tuple(seeds)


def flown_options(cfg):
    """The episode options a run trained with, from its `config.json`. `reward`, `dv_encoding` and
    `decisions_max` are required: every C5 config records them, and a default (5 decisions, say)
    would fly the policy under options it never trained on. The flags added later default to
    their off value, which is what a config written before them trained with."""
    missing = [k for k in ("reward", "dv_encoding", "decisions_max") if k not in cfg]
    if missing:
        raise KeyError(f"config.json lacks {missing}: the options the policy trained with are unknown")
    return dict(reward=cfg["reward"], dv_encoding=cfg["dv_encoding"], decisions_max=cfg["decisions_max"],
                done_output=cfg.get("done_output", False), observe_clock=cfg.get("observe_clock", False),
                direction_encoding=cfg.get("direction_encoding", "angle"))


def fly(policy, seed, coast, opts):
    """σ 0, as `evaluate`: returns the episode and its orders."""
    ep = new_episode("hardest", seed, coast=coast, **opts)
    orders = []
    while not ep.done:
        u = np.clip(policy(ep.observe()), 0.0, 1.0)
        b = decode(u, ep.dv_encoding, ep.done_output, ep.direction_encoding)
        order = {"dv_mps": round(float(b.dv_mps), 3), "angle_deg": round(math.degrees(b.angle_rad), 2)}
        if ep.direction_encoding == "vector":  # how far from the centre: a short vector's angle is fragile
            order["vector_length"] = round(math.hypot(u[2] - 0.5, u[3] - 0.5), 4)
        orders.append(order)
        ep.step(u)
    return ep, orders


def summary(ep, orders):
    R = ep.planet.radius_m
    fin = lambda x: round((float(x) - R) / 1e3, 2) if np.isfinite(x) else None
    return {"outcome": ep.outcome, "apoapsis_km": fin(ep.ship.r_apoapsis), "periapsis_km": fin(ep.ship.r_periapsis),
            "dv_spent_mps": round(float(ep.ship.dv_spent_mps), 2), "decisions": ep.decisions,
            "ended_by": ep.ended_by, "orders": orders}


def census(order_lists):
    os_ = [o for orders in order_lists for o in orders if o["dv_mps"] >= 1.0]
    a = [o["angle_deg"] for o in os_]
    out = {"orders_ge_1mps": len(a), "retrograde_abs_gt_90": sum(abs(x) > 90.0 for x in a),
           "radial_in_lt_0": sum(x < 0.0 for x in a)}
    lengths = [o["vector_length"] for o in os_ if "vector_length" in o]
    if lengths:
        out["vector_length_median"] = round(float(np.median(lengths)), 4)
        out["vector_length_lt_0_05"] = sum(x < 0.05 for x in lengths)
    return out


def evaluate_class(policy, coast, opts):
    out = {"coast": coast, "seeds": list(CLASS_SEEDS)}
    eps = [summary(*fly(policy, s, coast, opts)) for s in CLASS_SEEDS]
    out["class"] = {"episodes": len(eps), "on_target": sum(e["outcome"] == "on_target" for e in eps),
                    "stable": sum(e["outcome"] in ("on_target", "stable") for e in eps), "per_episode": eps}
    gate = [summary(*fly(policy, EVAL_SEED + k, coast, opts)) for k in range(8)]
    out["census"] = {"class": census([e["orders"] for e in eps]), "gate_0a": census([e["orders"] for e in gate])}
    if coast == "kepler":
        other = [summary(*fly(policy, s, "verlet", opts)) for s in CLASS_SEEDS]
        out["cross_check"] = {
            "verlet_on_target": sum(e["outcome"] == "on_target" for e in other),
            "verlet_stable": sum(e["outcome"] in ("on_target", "stable") for e in other),
            "outcomes_differ": [[i, a["outcome"], b["outcome"]] for i, (a, b) in enumerate(zip(eps, other))
                                if a["outcome"] != b["outcome"]]}
    return out


def load_policy(run_dir):
    from ksp_sim.rl import model as rl_model
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    m = rl_model.build_model(obs_dim=obs_dim(cfg.get("observe_clock", False)), hidden=cfg["hidden"],
                             layers=cfg["layers"],
                             action_dim=action_dim(cfg.get("done_output", False),
                                                   cfg.get("direction_encoding", "angle")))
    m.load_weights(os.path.join(run_dir, "latest.weights.h5"))
    return (lambda obs: policy_forward(m, obs)[0]), cfg


def main(argv=None):
    run_dirs = sys.argv[1:] if argv is None else argv
    if not run_dirs:
        print(__doc__)
        return 2
    for d in run_dirs:
        policy, cfg = load_policy(d)
        out = evaluate_class(policy, cfg.get("coast", "verlet"), flown_options(cfg))
        with open(os.path.join(d, OUT_NAME), "w") as f:
            json.dump(out, f, indent=1)
        c = out["class"]
        print(f"{d}: class {c['on_target']}/64 on target, {c['stable']}/64 stable; census {out['census']}"
              + (f"; verlet {out['cross_check']['verlet_on_target']}/64, differ {len(out['cross_check']['outcomes_differ'])}"
                 if "cross_check" in out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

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

A second evaluation (#102), written to `eval-class-lowering.json`: the starts that need lowering
(`needs_lowering`: apoapsis > 80 km and semi-major axis >= 70 km altitude), 16 in each of six
subclasses by start apoapsis (80-105, >= 105 km) and periapsis (< 70, 70-80, >= 80 km), the first
16 of each from env seed 2,100,000 up (`LOWERING_SEEDS`), flown and cross-checked the same way,
with on target per subclass and the census. Its range is disjoint from the first's, from
training's (ordinary seeds at most 1,099,063, oversampled ones from 100,000,000 up) and from
Gate 0a's.
"""
import json
import math
import os
import sys

import numpy as np

import ksp_sim
from ksp_sim.helmsman import (INTENT_BURNS, INTENTS, NOW_TOL_RAD, action_dim, decode, dv_to_target_mps, obs_dim,
                              true_anomaly)
from ksp_sim.rl.train_helmsman import EVAL_SEED, needs_lowering, new_episode, policy_forward, start_apsides_km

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

LOWERING_FROM = 2_100_000
LOWERING_SUBCLASSES = ("apo80-105/pe<70", "apo80-105/pe70-80", "apo80-105/pe>=80",
                       "apo>=105/pe<70", "apo>=105/pe70-80", "apo>=105/pe>=80")
LOWERING_SEEDS = {
    "apo80-105/pe<70": (2100047, 2100086, 2100103, 2100108, 2100126, 2100242, 2100255, 2100444,
                        2100452, 2100495, 2100541, 2100575, 2100611, 2100621, 2100750, 2100813),
    "apo80-105/pe70-80": (2100050, 2100092, 2100183, 2100266, 2100305, 2100359, 2100670, 2100710,
                          2100717, 2100722, 2100779, 2100803, 2100815, 2100922, 2101054, 2101124),
    "apo80-105/pe>=80": (2100028, 2100062, 2100159, 2100243, 2100327, 2100368, 2100427, 2100491,
                         2100585, 2100679, 2100711, 2100788, 2100900, 2100939, 2100968, 2101103),
    "apo>=105/pe<70": (2100080, 2100106, 2100357, 2100476, 2100569, 2100614, 2100798, 2100903,
                       2100926, 2101060, 2101484, 2101617, 2101768, 2101887, 2101910, 2102038),
    "apo>=105/pe70-80": (2100157, 2100185, 2100240, 2100267, 2100334, 2100350, 2100612, 2100702,
                         2100727, 2100821, 2100921, 2101007, 2101012, 2101061, 2101093, 2101120),
    "apo>=105/pe>=80": (2100093, 2100155, 2100169, 2100182, 2100191, 2100228, 2100237, 2100297,
                        2100410, 2100517, 2100545, 2100731, 2100791, 2100884, 2100890, 2101050),
}
LOWERING_OUT_NAME = "eval-class-lowering.json"


def lowering_subclass(apoapsis_km, periapsis_km):
    return (("apo80-105" if apoapsis_km < 105.0 else "apo>=105") + "/"
            + ("pe<70" if periapsis_km < 70.0 else "pe70-80" if periapsis_km < 80.0 else "pe>=80"))


def find_lowering_seeds(n=16):
    """The first `n` seeds of each subclass from LOWERING_FROM up among the starts that need lowering."""
    got, x = {k: [] for k in LOWERING_SUBCLASSES}, LOWERING_FROM
    while min(len(v) for v in got.values()) < n:
        apo, pe = start_apsides_km(x)
        if needs_lowering(apo, pe):
            k = lowering_subclass(apo, pe)
            if len(got[k]) < n:
                got[k].append(x)
        x += 1
    return {k: tuple(v) for k, v in got.items()}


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
                direction_encoding=cfg.get("direction_encoding", "angle"), intents=cfg.get("intents", False))


def wait_rad(ep, b):
    """How far ahead, in true anomaly, the order's point lies from where the vehicle is when it is
    ordered, in [0, 2 pi); 0 where the burn starts at once (no apsides, not bound, or a named apsis
    within NOW_TOL_RAD). The executor's own rules, read without flying."""
    nu = true_anomaly(ep.ship, ep.planet)
    e = ep.ship.eccentricity
    if not np.isfinite(nu) or not (np.isfinite(e) and e < 1.0):
        return 0.0
    to_go = (b.true_anomaly_rad - nu) % (2.0 * math.pi)
    if b.intent in INTENT_BURNS and min(to_go, 2.0 * math.pi - to_go) < NOW_TOL_RAD:
        return 0.0
    return to_go


def fly(policy, seed, coast, opts):
    """σ 0, as `evaluate`: returns the episode and its orders. Each order records, besides what
    was ordered, the delta-v still needed when it was ordered (`dv_needed_mps`), how far ahead its
    point lay (`wait_deg`), and whether it was flown, or what ended the episode first (#108, the
    owner's points on the free burn's absolute anomaly and on the sizes ordered)."""
    ep = new_episode("hardest", seed, coast=coast, **opts)
    orders = []
    while not ep.done:
        u = np.clip(policy(ep.observe()), 0.0, 1.0)
        b = decode(u, ep.dv_encoding, ep.done_output, ep.direction_encoding, ep.intents)
        order = {"dv_mps": round(float(b.dv_mps), 3), "angle_deg": round(math.degrees(b.angle_rad), 2),
                 "dv_needed_mps": None if ep.ship.crashed else round(dv_to_target_mps(ep.ship, ep.planet, ep.target_alt_m), 2)}
        if not b.done:
            order["wait_deg"] = round(math.degrees(wait_rad(ep, b)), 2)
        if ep.intents:  # which choice the decision named (#107); a "done" is no order to fly
            order["intent"] = b.intent
            if b.done:
                order["done"] = True
        if ep.direction_encoding == "vector":  # how far from the centre: a short vector's angle is fragile
            order["vector_length"] = round(math.hypot(u[2] - 0.5, u[3] - 0.5), 4)
        orders.append(order)
        n = len(ep.burns)
        ep.step(u)
        if not b.done:
            order["flown"] = len(ep.burns) > n
            if not order["flown"] and ep.done:
                order["ended_by"] = ep.ended_by
    return ep, orders


def summary(ep, orders):
    R = ep.planet.radius_m
    fin = lambda x: round((float(x) - R) / 1e3, 2) if np.isfinite(x) else None
    return {"outcome": ep.outcome, "apoapsis_km": fin(ep.ship.r_apoapsis), "periapsis_km": fin(ep.ship.r_periapsis),
            "dv_spent_mps": round(float(ep.ship.dv_spent_mps), 2), "decisions": ep.decisions,
            "ended_by": ep.ended_by, "orders": orders}


def census(order_lists):
    os_ = [o for orders in order_lists for o in orders if o["dv_mps"] >= 1.0 and not o.get("done")]
    a = [o["angle_deg"] for o in os_]
    out = {"orders_ge_1mps": len(a), "retrograde_abs_gt_90": sum(abs(x) > 90.0 for x in a),
           "radial_in_lt_0": sum(x < 0.0 for x in a)}
    lengths = [o["vector_length"] for o in os_ if "vector_length" in o]
    if lengths:
        out["vector_length_median"] = round(float(np.median(lengths)), 4)
        out["vector_length_lt_0_05"] = sum(x < 0.05 for x in lengths)
    named = [o["intent"] for o in os_ if "intent" in o]
    if named:  # orders of 1 m/s or more, by intent (#107)
        out["intents"] = {k: named.count(k) for k in INTENTS if k != "done"}
    free = [o for orders in order_lists for o in orders
            if "wait_deg" in o and o.get("intent", "free") == "free" and o["dv_mps"] > 0.0]
    if free:  # the free burn's point is an absolute anomaly: how often it lies over half an orbit ahead
        far = [o for o in free if o["wait_deg"] > 180.0]
        out["free_orders"] = {"orders": len(free), "wait_over_half_orbit": len(far),
                              "of_those_not_flown": {k: sum(o.get("ended_by") == k for o in far) for k in ("crash", "clock")},
                              "wait_deg_median": round(float(np.median([o["wait_deg"] for o in free])), 1)}
    every = [o["intent"] for orders in order_lists for o in orders if "intent" in o]
    if every:  # every decision, "done" and orders under 1 m/s included
        out["decisions_by_intent"] = {k: every.count(k) for k in INTENTS}
    return out


DV_BINS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)


def sizes(episodes):
    """What the on-target episodes ordered against what they needed (#108, the owner's question
    on log-spaced delta-v options): delta-v spent over the delta-v needed at the start (the
    scripted plan's price), and the orders' sizes in DV_BINS, as ordered and as a share of the
    delta-v still needed when ordered."""
    on = [e for e in episodes if e["outcome"] == "on_target" and e["orders"]]
    if not on:
        return {"episodes": 0}
    ratio = [e["dv_spent_mps"] / e["orders"][0]["dv_needed_mps"] for e in on if e["orders"][0]["dv_needed_mps"]]
    burns = [o for e in on for o in e["orders"] if not o.get("done") and o["dv_mps"] > 0.0]
    bins = np.histogram([o["dv_mps"] for o in burns], bins=DV_BINS)[0]
    share = [o["dv_mps"] / o["dv_needed_mps"] for o in burns if o.get("dv_needed_mps")]
    return {"episodes": len(on), "spent_over_needed_median": round(float(np.median(ratio)), 3) if ratio else None,
            "spent_over_needed_quartiles": [round(float(q), 3) for q in np.percentile(ratio, (25, 75))] if ratio else None,
            "orders": len(burns), "orders_by_size_mps": {f"{a:g}-{b:g}": int(n) for a, b, n in zip(DV_BINS, DV_BINS[1:], bins)},
            "ordered_over_needed_median": round(float(np.median(share)), 3) if share else None}


def evaluate_class(policy, coast, opts):
    out = {"coast": coast, "seeds": list(CLASS_SEEDS)}
    eps = [summary(*fly(policy, s, coast, opts)) for s in CLASS_SEEDS]
    out["class"] = {"episodes": len(eps), "on_target": sum(e["outcome"] == "on_target" for e in eps),
                    "stable": sum(e["outcome"] in ("on_target", "stable") for e in eps), "per_episode": eps}
    gate = [summary(*fly(policy, EVAL_SEED + k, coast, opts)) for k in range(8)]
    out["census"] = {"class": census([e["orders"] for e in eps]), "gate_0a": census([e["orders"] for e in gate])}
    out["sizes"] = {"class": sizes(eps), "gate_0a": sizes(gate)}
    if coast == "kepler":
        other = [summary(*fly(policy, s, "verlet", opts)) for s in CLASS_SEEDS]
        out["cross_check"] = {
            "verlet_on_target": sum(e["outcome"] == "on_target" for e in other),
            "verlet_stable": sum(e["outcome"] in ("on_target", "stable") for e in other),
            "outcomes_differ": [[i, a["outcome"], b["outcome"]] for i, (a, b) in enumerate(zip(eps, other))
                                if a["outcome"] != b["outcome"]]}
    return out


def evaluate_lowering(policy, coast, opts):
    """The second evaluation (#102): LOWERING_SEEDS, on target per subclass, the census, and a
    verlet re-fly when the coast is kepler."""
    seeds = [s for k in LOWERING_SUBCLASSES for s in LOWERING_SEEDS[k]]
    eps = [summary(*fly(policy, s, coast, opts)) for s in seeds]
    out = {"coast": coast, "seeds": {k: list(v) for k, v in LOWERING_SEEDS.items()},
           "lowering": {"episodes": len(eps), "on_target": sum(e["outcome"] == "on_target" for e in eps),
                        "stable": sum(e["outcome"] in ("on_target", "stable") for e in eps),
                        "per_subclass": {k: sum(e["outcome"] == "on_target" for e in eps[16 * i:16 * i + 16])
                                         for i, k in enumerate(LOWERING_SUBCLASSES)},
                        # the semi-major axis band 70-75 km: below R + 75 km the band is crossed
                        # below circular speed, so prograde and radial can finish it; the 70 km cut
                        # is empirical, and a gain here is not read as a learnt retrograde burn
                        "sma_70_75": {"episodes": sum(70.0 <= sum(start_apsides_km(s)) / 2.0 < 75.0 for s in seeds),
                                      "on_target": sum(e["outcome"] == "on_target" for s, e in zip(seeds, eps)
                                                       if 70.0 <= sum(start_apsides_km(s)) / 2.0 < 75.0)},
                        "per_episode": eps},
           "census": census([e["orders"] for e in eps]), "sizes": sizes(eps)}
    if coast == "kepler":
        other = [summary(*fly(policy, s, "verlet", opts)) for s in seeds]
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
                                                   cfg.get("direction_encoding", "angle"),
                                                   cfg.get("intents", False)))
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
        low = evaluate_lowering(policy, cfg.get("coast", "verlet"), flown_options(cfg))
        with open(os.path.join(d, LOWERING_OUT_NAME), "w") as f:
            json.dump(low, f, indent=1)
        print(f"{d}: lowering {low['lowering']['on_target']}/96 on target {low['lowering']['per_subclass']}, "
              f"sma 70-75 {low['lowering']['sma_70_75']}; "
              f"census {low['census']}"
              + (f"; verlet {low['cross_check']['verlet_on_target']}/96, differ {len(low['cross_check']['outcomes_differ'])}"
                 if "cross_check" in low else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

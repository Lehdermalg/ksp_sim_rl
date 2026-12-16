"""The "continue" test (#108, C5 link 16): is the named-intents arm's early "done" the reward's
choice or training's? For each Gate 0a start (424242-424249) and each start that needs lowering
(`evaluate_class.LOWERING_SEEDS`), the policy is flown as `evaluate_class` flies it (its mean
action, σ 0, its own coast). Where it claims "done" off target, the episode is copied at that
decision: the original takes the "done" (the reward the helmsman took), and the copy is flown on
by the scripted helmsman (`scripted_order`, which reads the intents) to its end: once under the
episode's own rules (the cap of decisions and the 4000 s clock; what training would have paid),
and once with the cap lifted (the clock alone).

    cd <tree> && PYTHONPATH=. python tools/continue_done.py <run dir> [<run dir> ...]

Writes `eval-continue.json` in each run directory: every such episode (start, state at "done",
reward taken, and each continuation's reward, outcome and ending), and per set and pooled: the
median gain, the share where continuing pays at least 0.1 more, the share where it ends on target.
Evaluation only: the policy and the episode are as trained.
"""
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_class as ec  # noqa: E402  (also asserts the package comes from this tree, L5)
from ksp_sim.helmsman import decode, dv_to_target_mps, scripted_order  # noqa: E402
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode  # noqa: E402

OUT_NAME = "eval-continue.json"
GAIN_PAYS = 0.1


def continuation(ep, cap: bool):
    """The scripted helmsman flies a copy of `ep` on to its end; with `cap` False the decision cap
    is lifted and only the clock ends it. The original is not touched."""
    c = copy.deepcopy(ep)
    if not cap:
        c.decisions_max = 10 ** 6
    reward = 0.0
    while not c.done:
        reward = c.step(scripted_order(c))
    return {"reward": round(float(reward), 4), "outcome": c.outcome, "ended_by": c.ended_by,
            "dv_more_mps": round(float(c.ship.dv_spent_mps - ep.ship.dv_spent_mps), 2),
            "decisions_more": c.decisions - ep.decisions}


def fly(policy, seed, coast, opts):
    """Flies the policy; returns the record of its "done" if that came off target, else None."""
    ep = new_episode("hardest", seed, coast=coast, **opts)
    R = ep.planet.radius_m
    while not ep.done:
        u = np.clip(policy(ep.observe()), 0.0, 1.0)
        b = decode(u, ep.dv_encoding, ep.done_output, ep.direction_encoding, ep.intents)
        if b.done and ep.outcome != "on_target":
            rec = {"seed": seed, "at_done": {
                "outcome": ep.outcome, "apoapsis_km": round((ep.ship.r_apoapsis - R) / 1e3, 2),
                "periapsis_km": round((ep.ship.r_periapsis - R) / 1e3, 2),
                "dv_to_target_mps": round(dv_to_target_mps(ep.ship, ep.planet, ep.target_alt_m), 2),
                "decisions": ep.decisions, "t_s": round(float(ep.t), 1)}}
            rec["continued"] = continuation(ep, cap=True)
            rec["continued_no_cap"] = continuation(ep, cap=False)
            rec["taken"] = {"reward": round(float(ep.step(u)), 4), "outcome": ep.outcome}
            return rec
        ep.step(u)
    return None


def tally(records, key="continued"):
    if not records:
        return {"episodes": 0}
    gain = [r[key]["reward"] - r["taken"]["reward"] for r in records]
    return {"episodes": len(records), "taken_median": round(float(np.median([r["taken"]["reward"] for r in records])), 4),
            "continued_median": round(float(np.median([r[key]["reward"] for r in records])), 4),
            "gain_median": round(float(np.median(gain)), 4),
            "gain_ge_0_1": sum(g >= GAIN_PAYS for g in gain), "gain_lt_0": sum(g < 0.0 for g in gain),
            "continued_on_target": sum(r[key]["outcome"] == "on_target" for r in records),
            "continued_crash": sum(r[key]["outcome"] == "crashed" for r in records),
            "taken_crash": sum(r["taken"]["outcome"] == "crashed" for r in records),
            "continued_ended_by": {k: sum(r[key]["ended_by"] == k for r in records) for k in ("done", "cap", "clock", "crash")}}


def evaluate_continue(policy, coast, opts):
    sets = {"gate_0a": [EVAL_SEED + k for k in range(8)],
            "lowering": [s for k in ec.LOWERING_SUBCLASSES for s in ec.LOWERING_SEEDS[k]]}
    out = {"coast": coast, "gain_pays": GAIN_PAYS}
    every = []
    for name, seeds in sets.items():
        recs = [r for r in (fly(policy, s, coast, opts) for s in seeds) if r is not None]
        every += recs
        out[name] = {"starts": len(seeds), "with_cap": tally(recs), "no_cap": tally(recs, "continued_no_cap"),
                     "per_episode": recs}
    out["pooled"] = {"with_cap": tally(every), "no_cap": tally(every, "continued_no_cap")}
    return out


def main(argv=None):
    run_dirs = sys.argv[1:] if argv is None else argv
    if not run_dirs:
        print(__doc__)
        return 2
    for d in run_dirs:
        policy, cfg = ec.load_policy(d)
        out = evaluate_continue(policy, cfg.get("coast", "verlet"), ec.flown_options(cfg))
        with open(os.path.join(d, OUT_NAME), "w") as f:
            json.dump(out, f, indent=1)
        print(f"{d}: gate_0a {out['gate_0a']['with_cap']}; lowering {out['lowering']['with_cap']}; "
              f"pooled no cap {out['pooled']['no_cap']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

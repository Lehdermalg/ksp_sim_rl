"""Gate 0p's measurement (#119; ROADMAP *Gate 0p, the pilot*): the scripted helmsman over the
scripted pilot against the scripted helmsman over the exact executor, from the same starts.

    cd <tree> && PYTHONPATH=. python tools/pilot_gate0p.py <out.json> [first_seed last_seed] [--pilot-run DIR]

With `--pilot-run`, the pilot is a learned one (#123): `LearnedPilot` with the run's latest
weights, its mean action (sigma 0), the run's throttle mapping (`throttle_map` in its
config.json; `linear` for runs before #125) and its order encoding (`order_encoding`; `linear`
for runs before #127), in place of `ScriptedPilot`. The measurement itself
is `ksp_sim/pilot_eval.py`.

The default seeds are Gate 0a's evaluation, 424242-424249, hardest starts, judged at 4000 s,
5 decisions, the Verlet coast and the linear Δv scale: the episode `evaluate` flies, with the
scripted helmsman's orders. Each episode is flown three times:

- `exact`: the exact executor, which points at once (the reference, C5 link 1);
- `pilot`: `ScriptedPilot`, which turns at the vehicle's rate (`ksp_sim/pilot.py`);
- `delayed`: a diagnostic. The exact executor, but the first burn ignites as late as the pilot's
  did, engine off in between. It separates what waiting for the first turn costs
  (`delayed` - `exact`) from everything else the pilot does (`pilot` - `delayed`).

Per episode: outcome, Δv spent (`dv_spent_mps`), decisions; for the pilot, every order's
ignition delay (time turning in place at its point) and pointing errors. Summary: on target per
side, Δv total and median, decisions, and the Δv ratio pilot / exact - 1 per episode, of the
medians and of the totals, over the episodes on target on both sides, with the others listed.
"""
import json
import sys

from ksp_sim.pilot_eval import EVAL_SEED, measure, summary


def learned(run_dir):
    import os
    from ksp_sim.pilot import PILOT_ACTION_DIM, PILOT_OBS_DIM
    from ksp_sim.rl import model as rl_model
    from ksp_sim.rl.train_pilot import learned_pilot_factory
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model = rl_model.build_model(obs_dim=PILOT_OBS_DIM, hidden=cfg["hidden"], layers=cfg["layers"],
                                 action_dim=PILOT_ACTION_DIM)
    model.load_weights(os.path.join(run_dir, "latest.weights.h5"))
    # runs before #125 have no throttle_map, and runs before #127 no order_encoding: both "linear"
    return learned_pilot_factory(model, cfg.get("throttle_map", "linear"), cfg.get("order_encoding", "linear"))


def main(argv):
    argv = list(argv)
    make_pilot = {}
    if "--pilot-run" in argv:
        i = argv.index("--pilot-run")
        make_pilot = {"make_pilot": learned(argv[i + 1])}
        del argv[i:i + 2]
    out_path = argv[1]
    first, last = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (EVAL_SEED, EVAL_SEED + 7)
    rows = [measure(s, **make_pilot) for s in range(first, last + 1)]
    result = {"seeds": [first, last], "rows": rows, "summary": summary(rows)}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    s = result["summary"]
    print(f"seed    exact: outcome dv dec | pilot: outcome dv dec first-turn-s | delayed dv | turn cost, rest")
    for r in rows:
        print(f"{r['seed']} {r['exact']['outcome']:9s} {r['exact']['dv_spent_mps']:7.1f} {r['exact']['decisions']} | "
              f"{r['pilot']['outcome']:9s} {r['pilot']['dv_spent_mps']:7.1f} {r['pilot']['decisions']} {r['first_turn_s']:5.1f} | "
              f"{r['delayed']['dv_spent_mps']:7.1f} | {r['first_turn_cost_mps']:+7.1f} {r['rest_cost_mps']:+6.2f}")
    for k in ("exact", "pilot", "delayed"):
        print(f"{k:8s} on target {s[k]['on_target']}/{s['episodes']}, crashed {s[k]['crashed']}, "
              f"dv total {s[k]['dv_total_mps']:.1f}, median {s[k]['dv_median_mps']:.1f}, decisions {s[k]['decisions']}")
    if "ratio_minus_1" in s:
        print("pilot / exact - 1, on target on both sides (%d):" % len(s["both_on_target"]),
              {k: round(v, 4) for k, v in s["ratio_minus_1"].items()})
    print("not on target on both sides:", s["not_both_on_target"])


if __name__ == "__main__":
    main(sys.argv)

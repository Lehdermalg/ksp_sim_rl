"""Gate 0p's measurement (#119; ROADMAP *Gate 0p, the pilot*): the scripted helmsman over the
scripted pilot against the scripted helmsman over the exact executor, from the same starts.

    cd <tree> && PYTHONPATH=. python tools/pilot_gate0p.py <out.json> [first_seed last_seed]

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
import statistics
import sys

from ksp_sim.helmsman import fly, scripted_order
from ksp_sim.pilot import ScriptedPilot
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode


class DelayedExact:
    """The exact executor, with its first burn ignited `delay_s` after reaching its point."""

    def __init__(self, delay_s: float):
        self.delay_s, self.orders = delay_s, 0

    def fly(self, episode, nu, dv_mps, angle_rad):
        episode.coast_to(nu)
        if self.orders == 0 and self.delay_s > 0.0:
            episode.coast_until(min(episode.t + self.delay_s, episode.episode_s))
        self.orders += 1
        if episode.ship.crashed or episode.t >= episode.episode_s:
            return None
        t0 = episode.t
        return _Flown(t0, episode.burn(dv_mps, angle_rad))


class _Flown:
    def __init__(self, t_ignite_s, delivered_mps):
        self.t_ignite_s, self.delivered_mps = t_ignite_s, delivered_mps


def side(ep) -> dict:
    return {"outcome": ep.outcome, "dv_spent_mps": float(ep.ship.dv_spent_mps), "decisions": ep.decisions,
            "ended_by": ep.ended_by,
            "burns": [{"t_s": t, "ordered_mps": float(o), "delivered_mps": float(d)} for t, o, d in ep.burns]}


def measure(seed: int) -> dict:
    exact = fly(new_episode("hardest", seed), scripted_order)
    pilot = ScriptedPilot()
    flown = fly(new_episode("hardest", seed, pilot=pilot), scripted_order)
    first_turn = pilot.flights[0].turn_s if pilot.flights else 0.0
    delayed = fly(new_episode("hardest", seed, pilot=DelayedExact(first_turn)), scripted_order)
    row = {"seed": seed, "exact": side(exact), "pilot": side(flown), "delayed": side(delayed),
           "first_turn_s": first_turn,
           "flights": [{"t_order_s": f.t_order_s, "t_arrive_s": f.t_arrive_s, "turn_s": f.turn_s,
                        "ordered_mps": float(f.ordered_mps), "delivered_mps": float(f.delivered_mps),
                        "error_at_ignition_deg": f.error_at_ignition_rad * 57.29577951308232,
                        "max_error_in_burn_deg": f.max_error_in_burn_rad * 57.29577951308232}
                       for f in pilot.flights]}
    row["first_turn_cost_mps"] = row["delayed"]["dv_spent_mps"] - row["exact"]["dv_spent_mps"]
    row["rest_cost_mps"] = row["pilot"]["dv_spent_mps"] - row["delayed"]["dv_spent_mps"]
    return row


def summary(rows: list) -> dict:
    out = {"episodes": len(rows)}
    for k in ("exact", "pilot", "delayed"):
        dv = [r[k]["dv_spent_mps"] for r in rows]
        out[k] = {"on_target": sum(r[k]["outcome"] == "on_target" for r in rows),
                  "crashed": sum(r[k]["outcome"] == "crashed" for r in rows),
                  "dv_total_mps": sum(dv), "dv_median_mps": statistics.median(dv),
                  "decisions": [r[k]["decisions"] for r in rows]}
    both = [r for r in rows if r["exact"]["outcome"] == r["pilot"]["outcome"] == "on_target"]
    out["both_on_target"] = [r["seed"] for r in both]
    out["not_both_on_target"] = [[r["seed"], r["exact"]["outcome"], r["pilot"]["outcome"]]
                                 for r in rows if r not in both]
    if both:
        p = [r["pilot"]["dv_spent_mps"] for r in both]
        e = [r["exact"]["dv_spent_mps"] for r in both]
        per = [a / b - 1.0 for a, b in zip(p, e)]
        out["ratio_minus_1"] = {"per_episode_median": statistics.median(per), "per_episode_max": max(per),
                                "per_episode_min": min(per), "of_medians": statistics.median(p) / statistics.median(e) - 1.0,
                                "of_totals": sum(p) / sum(e) - 1.0}
    return out


def main(argv):
    out_path = argv[1]
    first, last = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (EVAL_SEED, EVAL_SEED + 7)
    rows = [measure(s) for s in range(first, last + 1)]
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

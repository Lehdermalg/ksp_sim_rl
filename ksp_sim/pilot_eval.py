"""Gate 0p's measurement (#119, #123; ROADMAP *Gate 0p, the pilot*), shared by
`tools/pilot_gate0p.py` and `ksp_sim.rl.train_pilot`: the scripted helmsman over a pilot
against the scripted helmsman over the exact executor, from the same hardest starts (4000 s,
5 decisions, the Verlet coast, the linear Δv scale). See `tools/pilot_gate0p.py`."""
import statistics

from ksp_sim.helmsman import fly, scripted_order
from ksp_sim.pilot import ScriptedPilot
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode

DEV_SEEDS = range(1000, 1064)  # development seeds, never Gate 0a's evaluation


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


def measure(seed: int, make_pilot=ScriptedPilot) -> dict:
    exact = fly(new_episode("hardest", seed), scripted_order)
    pilot = make_pilot()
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



def measure_all(make_pilot, gate_seeds=range(EVAL_SEED, EVAL_SEED + 8), dev_seeds=DEV_SEEDS) -> dict:
    """Gate 0p's evaluation (Gate 0a's seeds) and the development evaluation, for one pilot."""
    out = {}
    for name, seeds in (("gate", gate_seeds), ("dev", dev_seeds)):
        rows = [measure(s, make_pilot) for s in seeds]
        out[name] = {"seeds": [min(seeds), max(seeds)], "rows": rows, "summary": summary(rows)}
    return out

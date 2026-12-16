"""The untrained helmsman's choices (#107), measured before any run: does every choice, "done"
included, get a real share of the decisions from the first epoch, and what becomes of the burns
it names?

    cd <tree> && PYTHONPATH=. python tools/untrained_intents.py [--seeds 1-8] [--out FILE]

For each seed, the policy is built as `train_helmsman.train` builds it before its first update
(`tf.keras.utils.set_random_seed(seed)`, then `build_model` with the arm's sizes and ten
outputs), and is read on three sets of starts:

- `eval`: Gate 0a's 8 starts and the 96 needs-lowering starts (`tools/evaluate_class.py`);
- `training`: the seed's own epoch-0 training starts (env seed N x 100000 + k, k < 64);
- `lowering`: the 96 needs-lowering starts alone.

For each set:

- `first_decision`: at each start's first observation, the probability of each choice under
  the epoch-0 noise (sigma 0.05 on each of the six scores; the highest picks), from `draws`
  samples, averaged over the starts, with its smallest value over the starts;
- `rollouts`: every start flown once as epoch 0 collects (sigma 0.05, the arm's options,
  `kepler`): each decision's choice, and for each burn choice what became of it (`fates`):
  - "at_apsis": a named burn flown within 0.1 rad of its apsis;
  - "early": a named burn flown farther from it, where the coast stopped short in the air
    (#109);
  - "now": flown at once on an orbit without apsides or not bound;
  - "flown": a free burn flown;
  - "zero": 0 m/s ordered, nothing flown;
  - "crash" / "clock": the coast met the ground or the window first, nothing flown;
- `sigma_0`: the choice the mean action makes at each first observation, as evaluation would.
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

from ksp_sim.controls import sample_action
from ksp_sim.helmsman import (ACTION_DIM, E_MIN, INTENT_BURNS, INTENT_DIM, INTENTS, action_dim, decode, obs_dim,
                              true_anomaly)
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode, policy_forward

OPTS = dict(reward="dv", dv_encoding="squared", decisions_max=10, coast="kepler", direction_encoding="vector",
            intents=True)
SIGMA = 0.05
FIRST = ACTION_DIM + 1  # the scores follow the vector action's four numbers
AT_APSIS_RAD = 0.1
FATES = ("at_apsis", "early", "now", "flown", "zero", "crash", "clock")


def _lowering_seeds():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate_class.py")
    spec = importlib.util.spec_from_file_location("evaluate_class", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [s for k in mod.LOWERING_SUBCLASSES for s in mod.LOWERING_SEEDS[k]]


def untrained_model(seed, hidden=64, layers=2):
    import tensorflow as tf
    from ksp_sim.rl import model as rl_model
    tf.keras.utils.set_random_seed(seed)
    return rl_model.build_model(obs_dim=obs_dim(False), hidden=hidden, layers=layers,
                                action_dim=action_dim(False, "vector", True))


def intent_probabilities(scores, sigma, rng, draws):
    """P(each choice) when every score gets N(0, sigma) noise and the highest picks."""
    x = np.clip(np.asarray(scores)[None, :] + sigma * rng.standard_normal((draws, INTENT_DIM)), 0.0, 1.0)
    return np.bincount(np.argmax(x, axis=1), minlength=INTENT_DIM) / draws


def fate(ep, order, burned_at):
    """What became of one burn choice, from the episode after its step and the state at the
    burn's start (None if nothing was flown)."""
    if order.dv_mps <= 0.0:
        return "zero"
    if burned_at is None:
        return "crash" if ep.ship.crashed else "clock"
    if order.intent == "free":
        return "flown"
    nu, e = burned_at
    if not np.isfinite(nu) or not e < 1.0 or e < E_MIN:
        return "now"
    target = INTENT_BURNS[order.intent][0]
    off = abs((nu - target + math.pi) % (2.0 * math.pi) - math.pi)
    return "at_apsis" if off <= AT_APSIS_RAD else "early"


def step_with_fate(ep, u):
    """One decision: (choice, fate), fate None for "done"."""
    order = decode(u, ep.dv_encoding, direction_encoding="vector", intents=True)
    seen, real = [], ep.burn

    def burn(dv, angle):  # the state where the burn starts
        seen.append((true_anomaly(ep.ship, ep.planet), float(ep.ship.eccentricity)))
        return real(dv, angle)
    ep.burn = burn
    try:
        ep.step(u)
    finally:
        del ep.burn  # the method again
    return order.intent, None if order.done else fate(ep, order, seen[0] if seen else None)


def roll(model, seed_start, rng):
    """One start flown at sigma 0.05: [(choice, fate or None)] per decision."""
    ep = new_episode("hardest", seed_start, **OPTS)
    out = []
    while not ep.done:
        mu, _ = policy_forward(model, ep.observe())
        out.append(step_with_fate(ep, sample_action(mu, SIGMA, rng)))
    return out


def measure_set(model, starts, rng, draws):
    probs, picks, counts = [], [], {k: 0 for k in INTENTS}
    fates = {k: {f: 0 for f in FATES} for k in INTENTS if k != "done"}
    spread = []
    for s in starts:
        mu, _ = policy_forward(model, new_episode("hardest", s, **OPTS).observe())
        scores = mu[FIRST:FIRST + INTENT_DIM]
        spread.append(float(scores.max() - scores.min()))
        probs.append(intent_probabilities(scores, SIGMA, rng, draws))
        picks.append(INTENTS[int(np.argmax(scores))])
        for choice, f in roll(model, s, rng):
            counts[choice] += 1
            if f is not None:
                fates[choice][f] += 1
    probs = np.array(probs)
    return {
        "starts": len(starts),
        "first_decision": {"mean": {k: round(float(probs[:, i].mean()), 4) for i, k in enumerate(INTENTS)},
                           "min_over_starts": {k: round(float(probs[:, i].min()), 4) for i, k in enumerate(INTENTS)},
                           "draws_per_start": draws},
        "score_spread": {"median": round(float(np.median(spread)), 5), "max": round(float(max(spread)), 5)},
        "rollouts": {"decisions": counts, "fates": fates},
        "sigma_0": {k: picks.count(k) for k in INTENTS},
    }


def measure(seed, sets, draws=4000):
    model = untrained_model(seed)
    rng = np.random.default_rng(seed)
    return {"seed": seed, **{name: measure_set(model, starts(seed), rng, draws) for name, starts in sets.items()}}


def start_sets(lowering):
    gate = [EVAL_SEED + k for k in range(8)]
    return {"eval": lambda seed: gate + lowering,
            "training": lambda seed: [seed * 100000 + k for k in range(64)],
            "lowering": lambda seed: lowering}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="1-8", help="a range a-b")
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--out")
    a = p.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    sets = start_sets(_lowering_seeds())
    out = []
    for seed in range(lo, hi + 1):
        r = measure(seed, sets, a.draws)
        out.append(r)
        print(json.dumps(r), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

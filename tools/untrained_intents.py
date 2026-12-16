"""The untrained helmsman's intents (#107), measured before any run: does every intent get a
real share of the decisions from the first epoch?

    cd <tree> && PYTHONPATH=. python tools/untrained_intents.py [--seeds 1-8] [--out FILE]

For each seed, the policy is built as `train_helmsman.train` builds it before its first update
(`tf.keras.utils.set_random_seed(seed)`, then `build_model` with the arm's sizes and nine
outputs), and is read on Gate 0a's 8 starts and the 96 needs-lowering starts
(`tools/evaluate_class.py`, `LOWERING_SEEDS`):

- `first_decision`: at each start's first observation, the probability of each intent under
  the epoch-0 noise (σ 0.05 on each of the five scores; the highest score picks), from
  `draws` samples, averaged over the starts, with its smallest value over the starts;
- `rollouts`: every start flown once as epoch 0 collects (σ 0.05, the arm's options, `kepler`),
  each decision's intent counted ("done" included);
- `sigma_0`: the intent the mean action picks at each first observation, as evaluation would:
  how far the initial weights already lean.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

from ksp_sim.controls import sample_action
from ksp_sim.helmsman import ACTION_DIM, INTENT_DIM, INTENTS, action_dim, obs_dim
from ksp_sim.rl.train_helmsman import EVAL_SEED, new_episode, policy_forward

OPTS = dict(reward="dv", dv_encoding="squared", decisions_max=10, coast="kepler", direction_encoding="vector",
            intents=True)
SIGMA = 0.05
FIRST = ACTION_DIM + 1  # the scores follow the vector action's four numbers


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
    """P(each intent) when every score gets N(0, sigma) noise and the highest picks."""
    x = np.clip(np.asarray(scores)[None, :] + sigma * rng.standard_normal((draws, INTENT_DIM)), 0.0, 1.0)
    return np.bincount(np.argmax(x, axis=1), minlength=INTENT_DIM) / draws


def measure(seed, starts, draws=4000):
    model = untrained_model(seed)
    rng = np.random.default_rng(seed)
    probs, picks, counts = [], [], {k: 0 for k in INTENTS + ("done",)}
    spread = []
    for s in starts:
        ep = new_episode("hardest", s, **OPTS)
        mu, _ = policy_forward(model, ep.observe())
        scores = mu[FIRST:FIRST + INTENT_DIM]
        spread.append(float(scores.max() - scores.min()))
        probs.append(intent_probabilities(scores, SIGMA, rng, draws))
        picks.append(INTENTS[int(np.argmax(scores))])
        while not ep.done:
            mu, _ = policy_forward(model, ep.observe())
            ep.step(sample_action(mu, SIGMA, rng))
        for k in ep.intent_log:
            counts[k] += 1
    probs = np.array(probs)
    return {
        "seed": seed, "starts": len(starts),
        "first_decision": {"mean": {k: round(float(probs[:, i].mean()), 4) for i, k in enumerate(INTENTS)},
                           "min_over_starts": {k: round(float(probs[:, i].min()), 4) for i, k in enumerate(INTENTS)},
                           "draws_per_start": draws},
        "score_spread": {"median": round(float(np.median(spread)), 5), "max": round(float(max(spread)), 5)},
        "rollouts": counts,
        "sigma_0": {k: picks.count(k) for k in INTENTS},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="1-8", help="a range a-b")
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--out")
    a = p.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    starts = [EVAL_SEED + k for k in range(8)] + _lowering_seeds()
    out = []
    for seed in range(lo, hi + 1):
        r = measure(seed, starts, a.draws)
        out.append(r)
        print(json.dumps(r), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

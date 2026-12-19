"""Train the pilot (Gate 0p, step two; #123): PPO on the decisions of `LearnedPilot`, each order
of a helmsman flown from its point to its burn's end. At the end, evaluate it as Gate 0p is
evaluated (`tools/pilot_gate0p.py`'s measurement, the learned pilot in place of the scripted one).

    python -m ksp_sim.rl.train_pilot --run-dir runs/pilot-s1 --seed 1 \\
        --helmsman runs/helm-over-s4 --helmsman runs/helm-over-s8 --helmsman runs/helm-log-s8

An epoch is `episodes_per_epoch` whole helmsman episodes from the hardest starts, flown on the
Verlet coast with the learned pilot. Each episode's helmsman is the scripted one (a share
`scripted_share`) or one of the learned helmsmen named, in turn (their own config, the policy's
mean action, as `evaluate` flies them). Every order the pilot flies is one PPO episode: its
decisions, then one reward at the end, `pilot.order_score` (minus the Δv the scripted helmsman
would need to take the pilot's orbit to the exact executor's from the same point, as a share of
the order). The training set's perturbations (ROADMAP: "with perturbations"):
- the start attitude, uniform, in a share `attitude_p` of episodes (otherwise radially up, as
  Gate 0a's starts);
- each order's Δv, log-uniform within a factor `dv_factor`, and its angle, uniform within
  `angle_deg`, in a share `order_p` of orders. The pilot and its exact reference fly the same
  perturbed order.

With `scheme="twin"` (#129, after C5 link 23) an episode trains one order instead of all of
them (`ksp_sim/pilot_twin.py`): the episode is flown plainly, the scripted turn-first pilot on
every order; one of the orders it flew, k, is picked uniformly; from a copy of the episode before
decision k the learned pilot flies order k and the scripted pilot every later one, to the
episode's end. Its one PPO episode is order k's decisions, and its reward the twin score: the
outcome cost of the scripted branch (the scripted pilot at k too) minus the learned branch's, in
units of 100 m/s (`pilot_twin.twin_score`). Only order k is perturbed (share `order_p`), the same
way in both branches; the orders before and after it are flown as the helmsman gives them, so
the score measures k alone and the scripted branch of an unperturbed k is the plain run. The
learned helmsmen are frozen and fly their mean action, so both branches get the same orders for
the same state.

With `--init-weights` (#131, after C5 link 24) training starts from another pilot's weights,
actor and critic, instead of a fresh initialisation: a run directory (its latest.weights.h5) or a
.weights.h5 file. The network is built and seeded as without it, then the weights are loaded over
it, so every random stream is the same as a fresh run's. The optimizer starts fresh (the weights
file holds no Adam moments). A source whose layer shapes differ from this run's (hidden, layers,
observation or action size), or whose run directory says another hidden, layers or throttle map,
is refused before anything is loaded. The source's path and sha256 go into meta.json, and the
loaded weights, before any update, into checkpoints/cp-init.weights.h5. Without the flag, nothing
of this happens and the run is the one it was.

Episode seeds are `PILOT_SEED_BASE + 1_000_000 * seed + 1000 * epoch + episode`: disjoint from
Gate 0a's 424242-424249, from the helmsman's training seeds (below 1.1e6 and from 1e8), from the
class seeds (2.0e6-2.2e6) and from the development seeds 1000-1063.
"""

import argparse
import csv
import dataclasses
import datetime as _dt
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from ksp_sim import pilot_twin
from ksp_sim.controls import gaussian_log_prob_np, sample_action
from ksp_sim.helmsman import fly, scripted_order
from ksp_sim.pilot import PILOT_ACTION_DIM, PILOT_OBS_DIM, THROTTLE_MAPS, LearnedPilot, ScriptedPilot
from ksp_sim.rl.advantages import compute_gae
from ksp_sim.rl.train import _git_meta, _log, _replace_json, _replace_weights
from ksp_sim.rl.train_helmsman import new_episode

PILOT_SEED_BASE = 7_000_000
METRIC_FIELDS = ["epoch", "orders", "decisions", "mean_score", "first_order_score", "mean_correction_mps",
                 "failed", "outcomes", "mean_dv_mps", "policy_loss", "value_loss", "sigma", "seconds"]
# With scheme "twin", after METRIC_FIELDS (whose correction is then nan, `failed` counts learned
# branches off target where the scripted one is on it, `outcomes` and `mean_dv_mps` are the
# learned branches'): per order number k (0 = the first order flown), how many and the mean
# score; the scripted branches' outcomes; the mean Δv learned - scripted where both are on target;
# episodes with no order flown.
TWIN_FIELDS = ["k_counts", "score_by_k", "scripted_outcomes", "both_on_target_ddv_mps", "skipped"]
# How an episode trains the pilot. "every-order": the learned pilot flies every order, each scored
# by `pilot.order_score` against the exact executor (#123). "twin": one order, scored by its
# twin trajectories (above; `pilot_twin`).
SCHEMES = ("every-order", "twin")
HELMSMAN_KEYS = ("reward", "dv_encoding", "decisions_max", "done_output", "observe_clock",
                 "direction_encoding", "intents")


@dataclass
class PilotConfig:
    helmsmen: list = field(default_factory=list)  # run dirs of learned helmsmen (their config.json, latest weights)
    scripted_share: float = 0.5   # share of episodes whose orders come from the scripted helmsman
    attitude_p: float = 0.5       # share of episodes started at a uniform attitude, not radially up
    order_p: float = 0.5          # share of orders perturbed
    dv_factor: float = 1.25       # an order's Δv x exp(U(-ln f, ln f))
    angle_deg: float = 10.0       # an order's angle + U(-a, a)
    epochs: int = 300
    episodes_per_epoch: int = 32
    seed: int = 1
    sigma: float = 0.1
    sigma_final: float | None = 0.02
    discount_factor: float = 1.0
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_passes: int = 4
    minibatch: int = 256
    value_coef: float = 0.5
    learning_rate: float = 3.0e-4
    clipnorm: float = 0.5
    hidden: int = 64
    layers: int = 2
    save_every: int = 20
    throttle_map: str = "linear"  # how u1 sets the throttle (pilot.THROTTLE_MAPS; #125)
    scheme: str = "every-order"   # how an episode trains the pilot (SCHEMES; #129)

    def __post_init__(self):
        if self.throttle_map not in THROTTLE_MAPS:
            raise ValueError(f"throttle_map must be one of {THROTTLE_MAPS}, not {self.throttle_map!r}")
        if self.scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, not {self.scheme!r}")
        if not 0.0 <= self.scripted_share <= 1.0:
            raise ValueError(f"scripted_share is a share in [0, 1], not {self.scripted_share!r}")
        if self.scripted_share < 1.0 and not self.helmsmen:
            raise ValueError("learned helmsmen are needed unless scripted_share is 1")
        if self.sigma_final is not None and not self.sigma_final > 0.0:
            raise ValueError(f"sigma_final must be > 0, not {self.sigma_final!r}")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def sigma_at(config: PilotConfig, epoch: int) -> float:
    if config.sigma_final is None or config.epochs <= 1:
        return config.sigma
    return config.sigma + (config.sigma_final - config.sigma) * epoch / (config.epochs - 1)


def episode_seed(config: PilotConfig, epoch: int, k: int) -> int:
    return PILOT_SEED_BASE + 1_000_000 * config.seed + 1000 * epoch + k


def metric_fields(config: PilotConfig) -> list:
    return METRIC_FIELDS + (TWIN_FIELDS if config.scheme == "twin" else [])


# ------------------------------------------------------------------ the policies, in numpy
def numpy_policy(weights):
    """The actor-critic of `rl.model.build_model` as numpy: `f(obs) -> (mu, value)`. Collection
    calls the network once per decision, and Keras' call overhead would dominate."""
    *trunk, wp, bp, wv, bv = [np.asarray(w, dtype=np.float32) for w in weights]
    layers = list(zip(trunk[0::2], trunk[1::2]))

    def f(obs):
        x = np.asarray(obs, dtype=np.float32)
        for w, b in layers:
            x = np.tanh(x @ w + b)
        return 1.0 / (1.0 + np.exp(-(x @ wp + bp))), float((x @ wv + bv)[0])
    return f


def load_helmsman(run_dir: str):
    """A learned helmsman's episode settings and its mean-action policy, from its run directory."""
    from ksp_sim.helmsman import action_dim, obs_dim
    from ksp_sim.rl import model as rl_model
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    kwargs = {k: cfg[k] for k in HELMSMAN_KEYS if cfg.get(k) is not None}
    model = rl_model.build_model(obs_dim=obs_dim(bool(cfg.get("observe_clock"))), hidden=cfg["hidden"],
                                 layers=cfg["layers"],
                                 action_dim=action_dim(bool(cfg.get("done_output")), cfg.get("direction_encoding", "angle"),
                                                       bool(cfg.get("intents"))))
    model.load_weights(os.path.join(run_dir, "latest.weights.h5"))
    f = numpy_policy(model.get_weights())
    return kwargs, (lambda ep: np.clip(f(ep.observe())[0], 0.0, 1.0))


def order_hook(config: PilotConfig, rng):
    def hook(episode, dv, angle):
        if rng.random() < config.order_p:
            dv = dv * math.exp(rng.uniform(-1.0, 1.0) * math.log(config.dv_factor))
            angle = angle + math.radians(rng.uniform(-config.angle_deg, config.angle_deg))
        return dv, angle
    return hook


def collect(policy_f, config: PilotConfig, epoch: int, rng, helmsmen):
    if config.scheme == "twin":
        return collect_twin(policy_f, config, epoch, rng, helmsmen)
    sigma = sigma_at(config, epoch)
    obs_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], []
    scores, firsts, corrections, failed, outcomes, dvs, n_dec = [], [], [], 0, {}, [], 0
    for k in range(config.episodes_per_epoch):
        record = []

        def sampled(obs):
            mu, value = policy_f(obs)
            action = sample_action(mu, sigma, rng)
            record.append((obs, action, float(np.sum(gaussian_log_prob_np(mu, sigma, action))), value))
            return action

        learned = rng.random() >= config.scripted_share
        kwargs, order_policy = helmsmen[(epoch * config.episodes_per_epoch + k) % len(helmsmen)] if learned \
            else ({}, scripted_order)
        pilot = LearnedPilot(sampled, score=True, order_hook=order_hook(config, rng), throttle_map=config.throttle_map)
        ep = new_episode("hardest", episode_seed(config, epoch, k), pilot=pilot, **kwargs)
        if rng.random() < config.attitude_p:
            ep.ship.attitude_rad = rng.uniform(-math.pi, math.pi)
        fly(ep, order_policy)
        outcomes[ep.outcome] = outcomes.get(ep.outcome, 0) + 1
        dvs.append(float(ep.ship.dv_spent_mps))
        start = 0
        for i, (n, flight) in enumerate(pilot.orders):
            part = record[start:start + n]
            start += n
            if not part:
                continue
            rewards = [0.0] * (len(part) - 1) + [flight.score]
            adv, vtar = compute_gae(rewards, [p[3] for p in part], 0.0, config.discount_factor, config.gae_lambda)
            obs_b.append(np.asarray([p[0] for p in part], dtype=np.float32))
            act_b.append(np.asarray([p[1] for p in part], dtype=np.float32))
            logp_b.append(np.asarray([p[2] for p in part], dtype=np.float32))
            adv_b.append(adv.astype(np.float32))
            ret_b.append(vtar.astype(np.float32))
            scores.append(flight.score)
            if i == 0:
                firsts.append(flight.score)
            if math.isfinite(flight.correction_mps):
                corrections.append(flight.correction_mps)
            else:
                failed += 1
        n_dec += len(record)
    advantages = np.concatenate(adv_b)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch = {"obs": np.concatenate(obs_b), "actions": np.concatenate(act_b), "log_probs": np.concatenate(logp_b),
             "advantages": advantages.astype(np.float32), "value_targets": np.concatenate(ret_b)}
    stats = {"orders": len(scores), "decisions": n_dec, "mean_score": float(np.mean(scores)),
             "first_order_score": float(np.mean(firsts)) if firsts else float("nan"),
             "mean_correction_mps": float(np.mean(corrections)) if corrections else float("nan"),
             "failed": failed, "outcomes": dict(sorted(outcomes.items())), "mean_dv_mps": float(np.mean(dvs)),
             "sigma": sigma}
    return batch, stats


def collect_twin(policy_f, config: PilotConfig, epoch: int, rng, helmsmen):
    """`collect` for scheme "twin": per episode one order k, flown by the sampled policy in the
    learned branch and scored by `pilot_twin.twin_score` (module docstring)."""
    sigma = sigma_at(config, epoch)
    obs_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], []
    scores, firsts, failed, outcomes, scripted_outcomes, dvs, n_dec = [], [], 0, {}, {}, [], 0
    by_k, ddv, skipped = {}, [], 0
    for i in range(config.episodes_per_epoch):
        record = []

        def sampled(obs):
            mu, value = policy_f(obs)
            action = sample_action(mu, sigma, rng)
            record.append((obs, action, float(np.sum(gaussian_log_prob_np(mu, sigma, action))), value))
            return action

        learned = rng.random() >= config.scripted_share
        kwargs, order_policy = helmsmen[(epoch * config.episodes_per_epoch + i) % len(helmsmen)] if learned \
            else ({}, scripted_order)
        ep = new_episode("hardest", episode_seed(config, epoch, i), **kwargs)
        if rng.random() < config.attitude_p:
            ep.ship.attitude_rad = rng.uniform(-math.pi, math.pi)
        copies, flown = pilot_twin.fly_plain(ep, order_policy)
        if not flown:
            skipped += 1
            continue
        k = int(rng.integers(len(flown)))
        before, action = copies[flown[k]]
        dv_factor, dangle = 1.0, 0.0
        if rng.random() < config.order_p:
            dv_factor = math.exp(rng.uniform(-1.0, 1.0) * math.log(config.dv_factor))
            dangle = math.radians(rng.uniform(-config.angle_deg, config.angle_deg))
        pilot = LearnedPilot(sampled, throttle_map=config.throttle_map)
        learned_ep = pilot_twin.branch(before, action, pilot, order_policy, dv_factor, dangle)
        scripted_ep = ep if (dv_factor, dangle) == (1.0, 0.0) else \
            pilot_twin.branch(before, action, ScriptedPilot(), order_policy, dv_factor, dangle)
        if not record:
            skipped += 1
            continue
        score = pilot_twin.twin_score(learned_ep, scripted_ep)
        rewards = [0.0] * (len(record) - 1) + [score]
        adv, vtar = compute_gae(rewards, [p[3] for p in record], 0.0, config.discount_factor, config.gae_lambda)
        obs_b.append(np.asarray([p[0] for p in record], dtype=np.float32))
        act_b.append(np.asarray([p[1] for p in record], dtype=np.float32))
        logp_b.append(np.asarray([p[2] for p in record], dtype=np.float32))
        adv_b.append(adv.astype(np.float32))
        ret_b.append(vtar.astype(np.float32))
        scores.append(score)
        by_k.setdefault(k, []).append(score)
        if k == 0:
            firsts.append(score)
        lo, so = learned_ep.outcome, scripted_ep.outcome
        outcomes[lo] = outcomes.get(lo, 0) + 1
        scripted_outcomes[so] = scripted_outcomes.get(so, 0) + 1
        failed += int(lo != "on_target" and so == "on_target")
        if lo == so == "on_target":
            ddv.append(float(learned_ep.ship.dv_spent_mps - scripted_ep.ship.dv_spent_mps))
        dvs.append(float(learned_ep.ship.dv_spent_mps))
        n_dec += len(record)
    advantages = np.concatenate(adv_b)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch = {"obs": np.concatenate(obs_b), "actions": np.concatenate(act_b), "log_probs": np.concatenate(logp_b),
             "advantages": advantages.astype(np.float32), "value_targets": np.concatenate(ret_b)}
    stats = {"orders": len(scores), "decisions": n_dec, "mean_score": float(np.mean(scores)),
             "first_order_score": float(np.mean(firsts)) if firsts else float("nan"),
             "mean_correction_mps": float("nan"), "failed": failed, "outcomes": dict(sorted(outcomes.items())),
             "mean_dv_mps": float(np.mean(dvs)), "sigma": sigma,
             "k_counts": json.dumps({str(k): len(v) for k, v in sorted(by_k.items())}),
             "score_by_k": json.dumps({str(k): round(float(np.mean(v)), 6) for k, v in sorted(by_k.items())}),
             "scripted_outcomes": json.dumps(dict(sorted(scripted_outcomes.items()))),
             "both_on_target_ddv_mps": float(np.mean(ddv)) if ddv else float("nan"), "skipped": skipped}
    return batch, stats


# ------------------------------------------------------------------ starting from another pilot
INIT_CONFIG_KEYS = ("hidden", "layers", "throttle_map")


def init_source(source: str) -> tuple:
    """The weights file and, if there is one, the run's config.json for `--init-weights`: a run
    directory gives its latest.weights.h5 and config.json; a .weights.h5 file gives itself and the
    config.json beside it, or one level up for a file in checkpoints/."""
    source = os.path.abspath(source)
    if os.path.isdir(source):
        h5, cfg = os.path.join(source, "latest.weights.h5"), os.path.join(source, "config.json")
    else:
        h5 = source
        here = os.path.dirname(source)
        cfg = os.path.join(here, "config.json")
        if not os.path.exists(cfg) and os.path.basename(here) == "checkpoints":
            cfg = os.path.join(os.path.dirname(here), "config.json")
    if not os.path.isfile(h5):
        raise FileNotFoundError(f"--init-weights: no weights file at {h5}")
    return h5, (cfg if os.path.isfile(cfg) else None)


def _h5_shapes(path: str) -> list:
    import h5py
    shapes = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, obj: shapes.append(tuple(obj.shape)) if isinstance(obj, h5py.Dataset) else None)
    return sorted(shapes)


def check_init_source(config: PilotConfig, h5: str, cfg_path) -> None:
    """Refuse a source that is not this run's network: another hidden, layers or throttle map in
    its run's config, or other layer shapes in the file (which also catches another observation
    or action size). Keras would refuse some of these too, but only after loading part of the file."""
    if cfg_path is not None:
        src = json.load(open(cfg_path))
        for key in INIT_CONFIG_KEYS:
            mine, theirs = getattr(config, key), src.get(key, "linear" if key == "throttle_map" else None)
            if mine != theirs:
                raise ValueError(f"--init-weights: the source run's {key} is {theirs!r}, this run's {mine!r} ({cfg_path})")
    want = sorted([(PILOT_OBS_DIM, config.hidden), (config.hidden,)]
                  + [(config.hidden, config.hidden), (config.hidden,)] * (config.layers - 1)
                  + [(config.hidden, PILOT_ACTION_DIM), (PILOT_ACTION_DIM,), (config.hidden, 1), (1,)])
    have = _h5_shapes(h5)
    if have != want:
        raise ValueError(f"--init-weights: {h5} holds layer shapes {have}, this run's network {want}")


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train(config: PilotConfig, run_dir: str, log=_log, init_weights: str | None = None) -> dict:
    import tensorflow as tf

    from ksp_sim.rl import model as rl_model

    init = None
    if init_weights is not None:
        h5, cfg_path = init_source(init_weights)
        check_init_source(config, h5, cfg_path)
        init = {"path": h5, "sha256": _sha256(h5), "config": cfg_path}
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        raise FileExistsError(f"{run_dir} already holds a run; pick a new --run-dir")
    tf.keras.utils.set_random_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = rl_model.build_model(obs_dim=PILOT_OBS_DIM, hidden=config.hidden, layers=config.layers,
                                 action_dim=PILOT_ACTION_DIM)
    if init is not None:
        model.load_weights(init["path"])  # over the seeded initialisation: the random streams stay a fresh run's
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate, epsilon=1e-7, clipnorm=config.clipnorm)
    helmsmen = [load_helmsman(d) for d in config.helmsmen]
    json.dump(config.to_dict(), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    meta = {**_git_meta(), "started": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "argv": sys.argv, "python": platform.python_version(), "tensorflow": tf.__version__,
            "numpy": np.__version__}
    if init is not None:
        meta["init_weights"] = init
    json.dump(meta, open(os.path.join(run_dir, "meta.json"), "w"), indent=2)
    if init is not None:
        _replace_weights(model, os.path.join(run_dir, "checkpoints", "cp-init.weights.h5"))
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(metric_fields(config))
    row = {}
    for epoch in range(config.epochs):
        t0 = time.time()
        batch, stats = collect(numpy_policy(model.get_weights()), config, epoch, rng, helmsmen)
        obs, actions = tf.constant(batch["obs"]), tf.constant(batch["actions"])
        old_logp, adv = tf.constant(batch["log_probs"]), tf.constant(batch["advantages"])
        vtar = tf.constant(batch["value_targets"])
        n = int(obs.shape[0])
        p_losses, v_losses = [], []
        for _ in range(config.ppo_passes):
            order = rng.permutation(n)
            for start in range(0, n, config.minibatch):
                idx = order[start:start + config.minibatch]
                with tf.GradientTape() as tape:
                    p_loss, v_loss = rl_model.losses(model, tf.gather(obs, idx), tf.gather(actions, idx),
                                                     tf.gather(old_logp, idx), tf.gather(adv, idx),
                                                     tf.gather(vtar, idx), stats["sigma"], clip=config.ppo_clip)
                    loss = p_loss + config.value_coef * v_loss
                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                p_losses.append(float(p_loss))
                v_losses.append(float(v_loss))
        row = {**{k: stats[k] for k in ("orders", "decisions", "mean_score", "first_order_score",
                                         "mean_correction_mps", "failed", "mean_dv_mps", "sigma")},
               "epoch": epoch, "outcomes": json.dumps(stats["outcomes"]), "policy_loss": float(np.mean(p_losses)),
               "value_loss": float(np.mean(v_losses)), "seconds": round(time.time() - t0, 2),
               **{k: stats[k] for k in TWIN_FIELDS if k in stats}}
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in metric_fields(config)])
        _replace_weights(model, os.path.join(run_dir, "latest.weights.h5"))
        if epoch % config.save_every == 0 or epoch == config.epochs - 1:
            _replace_weights(model, os.path.join(run_dir, "checkpoints", f"cp-{epoch:04d}.weights.h5"))
        log(f"epoch {epoch:4d} | score {row['mean_score']:+.4f} first {row['first_order_score']:+.4f} "
            f"| correction {row['mean_correction_mps']:6.2f} m/s | failed {row['failed']} | {stats['outcomes']} "
            f"| orders {row['orders']} decisions {row['decisions']} | sigma {row['sigma']:.4f} | {row['seconds']:.0f}s")
    return row


def learned_pilot_factory(model_or_weights, throttle_map: str = "linear"):
    """Gate 0p's evaluation flies the policy's mean action (sigma 0), with the run's throttle mapping."""
    weights = model_or_weights.get_weights() if hasattr(model_or_weights, "get_weights") else model_or_weights
    f = numpy_policy(weights)
    return lambda: LearnedPilot(lambda obs: np.clip(f(obs)[0], 0.0, 1.0), throttle_map=throttle_map)


STR_CHOICES = {"throttle_map": THROTTLE_MAPS, "scheme": SCHEMES}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--helmsman", action="append", default=[], dest="helmsmen")
    for f in dataclasses.fields(PilotConfig):
        if f.name == "helmsmen":
            continue
        if isinstance(f.default, str):
            p.add_argument("--" + f.name.replace("_", "-"), default=None, choices=STR_CHOICES[f.name])
            continue
        kind = float if isinstance(f.default, float) else int
        p.add_argument("--" + f.name.replace("_", "-"), type=kind, default=None)
    p.add_argument("--init-weights", default=None,
                   help="start from these weights, actor and critic: a run directory or a .weights.h5 file (#131)")
    p.add_argument("--no-eval", action="store_true")
    a = p.parse_args(argv)
    kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(PilotConfig)
          if f.name != "helmsmen" and getattr(a, f.name) is not None}
    config = PilotConfig(helmsmen=[os.path.abspath(d) for d in a.helmsmen], **kw)
    train(config, a.run_dir, init_weights=a.init_weights)
    if not a.no_eval:
        import tensorflow as tf  # noqa: F401
        from ksp_sim.pilot_eval import measure_all
        from ksp_sim.rl import model as rl_model
        model = rl_model.build_model(obs_dim=PILOT_OBS_DIM, hidden=config.hidden, layers=config.layers,
                                     action_dim=PILOT_ACTION_DIM)
        model.load_weights(os.path.join(a.run_dir, "latest.weights.h5"))
        result = measure_all(learned_pilot_factory(model, config.throttle_map))
        _replace_json(result, os.path.join(a.run_dir, "eval-pilot.json"))
        s = result["gate"]["summary"]
        _log(f"Gate 0p evaluation: pilot on target {s['pilot']['on_target']}/8, Δv {s['pilot']['dv_total_mps']:.1f} "
             f"against exact {s['exact']['dv_total_mps']:.1f}; per-episode excess max "
             f"{s.get('ratio_minus_1', {}).get('per_episode_max', float('nan')):+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

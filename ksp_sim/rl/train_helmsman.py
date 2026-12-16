"""Train the helmsman (#59, FINDINGS C5): PPO over a few ordered burns per episode, executed
exactly by `ksp_sim.helmsman`. At the end, evaluate it as Gate 0a is evaluated.

    python -m ksp_sim.rl.train_helmsman --run-dir runs/helm-s1 --seed 1 --env-seed 100000

The run directory holds config.json, meta.json, metrics.csv, latest.weights.h5, checkpoints/
and, after training, eval-helmsman.json. No --resume: a run takes minutes.

Scope of an episode: a start state (the hardest curriculum level, i.e. Gate 0a's start
distribution, or the fixed grazing start), at most `decisions_max` decisions (default
`DECISIONS_MAX`), the orbit judged
at 4000 s. Every episode ends in a terminal state, so nothing is bootstrapped.
"""

import argparse
import csv
import dataclasses
import datetime as _dt
import json
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ksp_sim.controls import gaussian_log_prob_np, sample_action
from ksp_sim.environment import Environment
from ksp_sim.helmsman import (COASTS, DECISIONS_MAX, DIRECTION_ENCODINGS, DV_ENCODINGS, INTENT_DIM, REWARDS, SHAPINGS, HelmsmanEpisode,
                              _check_direction, action_dim, obs_dim, dv_to_target_mps)
from ksp_sim.rl.advantages import compute_gae
from ksp_sim.rl.train import _git_meta, _log, _replace_json, _replace_weights

HARDEST = 1.0e6  # a progress signal past the top of the curriculum, as `evaluate` uses
GRAZING = {"start_alt_m": 75.0e3, "start_other_apsis_alt_m": 0.0}
EVAL_SEED = 424242  # Gate 0a's evaluation seeds: 424242-424249
# Oversampling (#102): a share of each epoch's starts drawn from the hardest distribution
# restricted to the starts that need lowering (`needs_lowering`), by rejection from their own
# seed range:
# OVERSAMPLE_FROM + 1000 * env_seed + OVERSAMPLE_STRIDE * epoch + j, j = 0, 1, ... That range lies
# above every other seed stream (training's env_seed + 1000 * epoch + k, Gate 0a's 424242-424249,
# the class evaluation's 2,000,101-2,001,440). For env seeds that are multiples of 100000, as
# in C5, two runs' ranges are 1e8 apart.
LOWERING_APO_KM = 80.0     # above the target band's top
LOWERING_SMA_KM = 70.0     # semi-major axis altitude, (apoapsis + periapsis) / 2
OVERSAMPLE_FROM = 100_000_000
OVERSAMPLE_STRIDE = 2000   # probes per epoch: ~180 such starts expected, a share of 16 needs far fewer

METRIC_FIELDS = ["epoch", "mean_return", "max_return", "mean_decisions", "mean_dv_mps", "outcomes",
                 "policy_loss", "value_loss", "seconds", "ended_by", "ended_by_outcome", "sigma"]


@dataclass
class HelmsmanConfig:
    start: str = "hardest"         # "hardest" (Gate 0a's start distribution) | "grazing"
    reward: str = "k10"            # "k10" (C5 link 2) | "dv": delta-v to target (#40)
    dv_encoding: str = "linear"    # u1 -> delta-v: "linear" (links 2-3) | "squared" (#75 review) | "log" (#110)
    decisions_max: int = DECISIONS_MAX  # orders per episode; 5 in links 2-4
    done_output: bool = False      # "done" as a fourth output, u1 delta-v only (C5, the "done" arm)
    coast: str = "verlet"          # "verlet" (links 1-6) | "kepler": exact orbit above the atmosphere
    observe_clock: bool = False    # the share of the 4000 s window left, as a 12th observation (C5)
    direction_encoding: str = "angle"  # "vector": the burn's direction as a 2-vector, u2 and u3 (#99)
    oversample_class: float = 0.0  # share of each epoch's starts that need lowering (#102); 0: off
    intents: bool = False          # each decision first picks a named intent (#107); needs "vector"
    shaping: str = "none"          # "potential": each decision earns the change in the state's score (#111)
    epochs: int = 300
    episodes_per_epoch: int = 64
    seed: int = 9171
    env_seed: int = 0              # episode seeds are env_seed + 1000 * epoch + episode
    sigma: float = 0.05            # exploration noise on each action number (at epoch 0)
    sigma_final: float | None = None  # None: sigma throughout; else linear from sigma to this (C5)
    discount_factor: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_passes: int = 6
    minibatch: int = 64
    value_coef: float = 0.5
    learning_rate: float = 1.0e-3
    clipnorm: float = 0.5
    hidden: int = 64
    layers: int = 2
    save_every: int = 20

    def __post_init__(self):
        _check_direction(self.direction_encoding, self.done_output, self.intents)
        if self.shaping not in SHAPINGS:
            raise ValueError(f"shaping must be one of {SHAPINGS}, not {self.shaping!r}")
        if not 0.0 <= self.oversample_class < 1.0:
            raise ValueError(f"oversample_class is a share in [0, 1), not {self.oversample_class!r}")
        if self.oversample_class > 0.0:
            if self.start != "hardest":
                raise ValueError("oversample_class draws from the hardest start distribution only")
            if class_episodes(self) < 1:
                raise ValueError(f"oversample_class {self.oversample_class} gives no class episode "
                                 f"in {self.episodes_per_epoch}")
        if self.sigma_final is not None and not self.sigma_final > 0.0:
            raise ValueError(f"sigma_final must be > 0 (the log-probabilities divide by it), "
                             f"not {self.sigma_final!r}")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def sigma_at(config: HelmsmanConfig, epoch: int) -> float:
    """The exploration noise of `epoch`: `config.sigma` throughout without `sigma_final`;
    with it, linear from `sigma` at epoch 0 to exactly `sigma_final` at the last epoch."""
    if config.sigma_final is None:
        return config.sigma
    if config.epochs <= 1:
        return config.sigma
    f = epoch / (config.epochs - 1)
    return (1.0 - f) * config.sigma + f * config.sigma_final


def class_episodes(config: HelmsmanConfig) -> int:
    """How many of each epoch's episodes come from the class: round(share x episodes)."""
    return int(round(config.oversample_class * config.episodes_per_epoch))


def needs_lowering(apoapsis_km: float, periapsis_km: float) -> bool:
    """A start whose apoapsis is above the target band and whose orbit doesn't fall through
    the band below circular speed: apoapsis > 80 km and semi-major axis >= 70 km altitude.
    Link 10's policies put about 1 % of these on target and 93-100 % of the rest (#102)."""
    return apoapsis_km > LOWERING_APO_KM and (apoapsis_km + periapsis_km) / 2.0 >= LOWERING_SMA_KM


def start_apsides_km(seed: int) -> tuple:
    """A hardest start's apoapsis and periapsis altitude, km."""
    ep = new_episode("hardest", seed)
    R = ep.planet.radius_m
    return (ep.ship.r_apoapsis - R) / 1e3, (ep.ship.r_periapsis - R) / 1e3


def epoch_seeds(config: HelmsmanConfig, epoch: int) -> list:
    """The env seeds of one epoch's episodes. Off (share 0): env_seed + 1000 * epoch + k for every
    k, as always. On: the first episodes_per_epoch - n of those, then n class starts, the first n
    seeds of the epoch's own oversampling range whose start `needs_lowering`."""
    n = class_episodes(config)
    seeds = [config.env_seed + 1000 * epoch + k for k in range(config.episodes_per_epoch - n)]
    if n:
        base = OVERSAMPLE_FROM + 1000 * config.env_seed + OVERSAMPLE_STRIDE * epoch
        found = []
        for x in range(base, base + OVERSAMPLE_STRIDE):
            if needs_lowering(*start_apsides_km(x)):
                found.append(x)
                if len(found) == n:
                    break
        if len(found) < n:
            raise RuntimeError(f"epoch {epoch}: {len(found)} class starts in {OVERSAMPLE_STRIDE} probes, {n} needed")
        seeds += found[:n]
    return seeds


def start_kwargs(start: str) -> dict:
    if start == "hardest":
        return {"progress_signal": HARDEST}
    if start == "grazing":
        return dict(GRAZING)
    raise ValueError(f"start must be 'hardest' or 'grazing', not {start!r}")


def new_episode(start: str, seed: int, reward: str = "k10", dv_encoding: str = "linear",
                decisions_max: int = DECISIONS_MAX, done_output: bool = False,
                coast: str = "verlet", observe_clock: bool = False,
                direction_encoding: str = "angle", intents: bool = False, shaping: str = "none",
                discount: float = 0.99) -> HelmsmanEpisode:
    env = Environment(model=None, reinforcement_learning=False, dt=1.0, max_steps=1, seed=seed,
                      **start_kwargs(start))
    return HelmsmanEpisode.from_environment(env, reward=reward, dv_encoding=dv_encoding,
                                            decisions_max=decisions_max, done_output=done_output,
                                            coast=coast, observe_clock=observe_clock,
                                            direction_encoding=direction_encoding, intents=intents,
                                            shaping=shaping, discount=discount)


def policy_forward(model, obs):
    mu, value = model(obs[np.newaxis].astype("float32"), training=False)
    return np.asarray(mu)[0].astype(float), float(np.asarray(value)[0, 0])


def collect(model, config: HelmsmanConfig, epoch: int, rng):
    """One epoch's episodes at the epoch's sigma (`sigma_at`), returned in `stats["sigma"]`:
    the update must use the same value, or its log-probabilities are not the collected ones."""
    sigma = sigma_at(config, epoch)
    obs_b, act_b, logp_b, adv_b, ret_b = [], [], [], [], []
    returns, decisions, dvs, outcomes, ended_by, terminals = [], [], [], [], [], []
    intents, intents_lowering = Counter(), Counter()
    ties = 0  # decisions whose top choice score is shared: only where the sample's clip put two at one edge
    for seed in epoch_seeds(config, epoch):
        ep = new_episode(config.start, seed, reward=config.reward,
                         dv_encoding=config.dv_encoding, decisions_max=config.decisions_max,
                         done_output=config.done_output, coast=config.coast,
                         observe_clock=config.observe_clock, direction_encoding=config.direction_encoding,
                         intents=config.intents, shaping=config.shaping,
                         discount=config.discount_factor)  # F's gamma is the learner's own (Ng et al.)
        R = ep.planet.radius_m
        lowering = needs_lowering((ep.ship.r_apoapsis - R) / 1e3, (ep.ship.r_periapsis - R) / 1e3)
        obs_l, act_l, logp_l, val_l, rew_l = [], [], [], [], []
        while not ep.done:
            obs = ep.observe()
            mu, value = policy_forward(model, obs)
            action = sample_action(mu, sigma, rng)
            if config.intents:
                scores = action[-INTENT_DIM:]
                ties += int(np.count_nonzero(scores == scores.max()) > 1)
            obs_l.append(obs)
            act_l.append(action)
            logp_l.append(float(np.sum(gaussian_log_prob_np(mu, sigma, action))))
            val_l.append(value)
            rew_l.append(ep.step(action))
        adv, vtar = compute_gae(rew_l, val_l, 0.0, config.discount_factor, config.gae_lambda)
        obs_b.append(np.asarray(obs_l, dtype=np.float32))
        act_b.append(np.asarray(act_l, dtype=np.float32))
        logp_b.append(np.asarray(logp_l, dtype=np.float32))
        adv_b.append(adv.astype(np.float32))
        ret_b.append(vtar.astype(np.float32))
        returns.append(float(sum(rew_l)))
        terminals.append(float(ep.terminal_reward))
        decisions.append(ep.decisions)
        dvs.append(float(ep.ship.dv_spent_mps))
        outcomes.append(ep.outcome)
        ended_by.append(ep.ended_by)
        intents.update(ep.intent_log)
        if lowering:
            intents_lowering.update(ep.intent_log)

    advantages = np.concatenate(adv_b)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch = {
        "obs": np.concatenate(obs_b), "actions": np.concatenate(act_b), "log_probs": np.concatenate(logp_b),
        "advantages": advantages.astype(np.float32), "value_targets": np.concatenate(ret_b),
    }
    stats = {
        "mean_return": float(np.mean(returns)), "max_return": float(np.max(returns)),
        "mean_decisions": float(np.mean(decisions)), "mean_dv_mps": float(np.mean(dvs)),
        "outcomes": {k: outcomes.count(k) for k in sorted(set(outcomes))},
        "ended_by": {k: ended_by.count(k) for k in sorted(set(ended_by))},
        # joint count, e.g. {"done/on_target": 3, "cap/stable": 40}: are the stops aimed?
        "ended_by_outcome": dict(sorted(Counter(f"{e}/{o}" for e, o in zip(ended_by, outcomes)).items())),
        "sigma": sigma,
    }
    if config.intents:  # every decision's choice, "done" included: what the policy picks (#107),
        stats["intents"] = dict(sorted(intents.items()))  # and on the starts that need lowering
        stats["intents_lowering"] = dict(sorted(intents_lowering.items()))
        stats["intent_ties"] = ties
    if config.shaping != "none":  # the unshaped return, on the control's scale (#111)
        stats["mean_terminal_reward"] = float(np.mean(terminals))
    return batch, stats


def train(config: HelmsmanConfig, run_dir: str, log=_log) -> dict:
    import tensorflow as tf

    from ksp_sim.rl import model as rl_model

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        raise FileExistsError(f"{run_dir} already holds a run; pick a new --run-dir")
    tf.keras.utils.set_random_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = rl_model.build_model(obs_dim=obs_dim(config.observe_clock), hidden=config.hidden,
                                 layers=config.layers, action_dim=action_dim(config.done_output, config.direction_encoding,
                                                                             config.intents))
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate, epsilon=1e-7,
                                         clipnorm=config.clipnorm)
    json.dump(config.to_dict(), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    meta = {**_git_meta(), "started": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "argv": sys.argv, "python": platform.python_version(), "tensorflow": tf.__version__,
            "numpy": np.__version__}
    json.dump(meta, open(os.path.join(run_dir, "meta.json"), "w"), indent=2)
    fields = (METRIC_FIELDS + (["intents", "intents_lowering", "intent_ties"] if config.intents else [])
              + (["mean_terminal_reward"] if config.shaping != "none" else []))  # off: as before
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    row = {}
    for epoch in range(config.epochs):
        t0 = time.time()
        batch, stats = collect(model, config, epoch, rng)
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
                    p_loss, v_loss = rl_model.losses(
                        model, tf.gather(obs, idx), tf.gather(actions, idx), tf.gather(old_logp, idx),
                        tf.gather(adv, idx), tf.gather(vtar, idx), stats["sigma"], clip=config.ppo_clip)
                    loss = p_loss + config.value_coef * v_loss
                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                p_losses.append(float(p_loss))
                v_losses.append(float(v_loss))
        row = {"epoch": epoch, **{k: stats[k] for k in ("mean_return", "max_return", "mean_decisions",
                                                         "mean_dv_mps")},
               "outcomes": json.dumps(stats["outcomes"]), "policy_loss": float(np.mean(p_losses)),
               "value_loss": float(np.mean(v_losses)), "seconds": round(time.time() - t0, 2),
               "ended_by": json.dumps(stats["ended_by"]),
               "ended_by_outcome": json.dumps(stats["ended_by_outcome"]), "sigma": stats["sigma"]}
        if config.intents:
            row["intents"] = json.dumps(stats["intents"])
            row["intents_lowering"] = json.dumps(stats["intents_lowering"])
            row["intent_ties"] = stats["intent_ties"]
        if config.shaping != "none":
            row["mean_terminal_reward"] = stats["mean_terminal_reward"]
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        _replace_weights(model, os.path.join(run_dir, "latest.weights.h5"))
        if epoch % config.save_every == 0 or epoch == config.epochs - 1:
            _replace_weights(model, os.path.join(run_dir, "checkpoints", f"cp-{epoch:04d}.weights.h5"))
        log(f"epoch {epoch:4d} | return {row['mean_return']:+.3f} (max {row['max_return']:+.3f}) "
            f"| decisions {row['mean_decisions']:.2f} | dv {row['mean_dv_mps']:6.1f} m/s "
            f"| loss {row['policy_loss']:+.4f}/{row['value_loss']:.4f} | {stats['outcomes']} "
            f"| ended by {stats['ended_by']} | {row['seconds']:.0f}s"
            + (f" | sigma {stats['sigma']:.4f}" if config.sigma_final is not None else "")
            + (f" | intents {stats['intents']}" if config.intents else ""))
    return row


# ------------------------------------------------------------------ evaluation
def fly_deterministic(model, ep: HelmsmanEpisode) -> HelmsmanEpisode:
    while not ep.done:
        mu, _ = policy_forward(model, ep.observe())
        ep.step(np.clip(mu, 0.0, 1.0))
    return ep


def episode_summary(ep: HelmsmanEpisode, start_vf: float) -> dict:
    s, R = ep.ship, ep.planet.radius_m
    fin = lambda x: round((float(x) - R) / 1e3, 2) if np.isfinite(x) else None
    return {"start_vf": round(start_vf, 3), "outcome": ep.outcome, "on_target": ep.outcome == "on_target",
            "stable_orbit": ep.outcome in ("on_target", "stable"), "apoapsis_km": fin(s.r_apoapsis),
            "periapsis_km": fin(s.r_periapsis), "dv_spent_mps": round(float(s.dv_spent_mps), 1),
            # how far the final orbit is from the target, in delta-v (#40); recorded for every
            # reward, so k10 and dv runs compare on one scale. Evaluation only.
            "dv_to_target_mps": None if s.crashed else round(dv_to_target_mps(s, ep.planet, ep.target_alt_m), 2),
            "decisions": ep.decisions, "ended_by": ep.ended_by,
            "burns": [{"t_s": round(t, 1), "ordered_mps": round(float(o), 1), "delivered_mps": round(float(d), 1)}
                      for t, o, d in ep.burns],
            **({"intents": list(ep.intent_log)} if ep.intents else {})}


def evaluate(model, episodes: int = 8, dv_encoding: str = "linear", decisions_max: int = DECISIONS_MAX,
             done_output: bool = False, coast: str = "verlet", observe_clock: bool = False,
             direction_encoding: str = "angle", intents: bool = False) -> dict:
    """Fixed grazing start (1 episode: deterministic) and Gate 0a's evaluation: the hardest start
    distribution, seeds 424242-424249, the policy's mean action (sigma 0), judged at 4000 s.
    `dv_encoding`, `decisions_max`, `done_output`, `observe_clock`, `direction_encoding` and `intents` must be the ones the policy
    trained with (its config's). `coast` may differ from training's; each section records the one flown."""
    out = {}
    for name, start, n in (("fixed_grazing", "grazing", 1), ("hardest", "hardest", episodes)):
        eps = []
        for k in range(n):
            ep = new_episode(start, EVAL_SEED + k, dv_encoding=dv_encoding, decisions_max=decisions_max,
                             done_output=done_output, coast=coast, observe_clock=observe_clock,
                             direction_encoding=direction_encoding, intents=intents)
            vf = ep.ship.norm_velocity_mps / ep.planet.orbital_velocity_mps(ep.ship.current_alt_m)
            eps.append(episode_summary(fly_deterministic(model, ep), vf))
        dv = [e["dv_spent_mps"] for e in eps]
        out[name] = {"episodes": n, "coast": coast, "stable_orbits": sum(e["stable_orbit"] for e in eps),
                     "on_target_orbits": sum(e["on_target"] for e in eps),
                     "dv_spent_mps": [min(dv), float(np.median(dv)), max(dv)], "per_episode": eps}
    return out


EVAL_SECTIONS = ("fixed_grazing", "hardest")


def compare_coasts(result: dict, other: dict) -> dict:
    """The cross-check of one evaluation against the same weights flown with another coast
    (C5, the training-coast protocol): on target and stable per section under each coast, the
    episodes whose outcome differs as [section, index, this outcome, other outcome], and the
    largest apsis gaps (km) over the episodes where both coasts end on an orbit."""
    this_coast, other_coast = result["hardest"]["coast"], other["hardest"]["coast"]
    counts = {c: {} for c in (this_coast, other_coast)}
    differ, d_apo, d_peri = [], [], []
    for name in EVAL_SECTIONS:
        a, b = result[name], other[name]
        for coast, r in ((this_coast, a), (other_coast, b)):
            counts[coast][name] = {"on_target": r["on_target_orbits"], "stable": r["stable_orbits"],
                                   "episodes": r["episodes"]}
        for k, (x, y) in enumerate(zip(a["per_episode"], b["per_episode"])):
            if x["outcome"] != y["outcome"]:
                differ.append([name, k, x["outcome"], y["outcome"]])
            if None not in (x["apoapsis_km"], y["apoapsis_km"], x["periapsis_km"], y["periapsis_km"]):
                d_apo.append(abs(x["apoapsis_km"] - y["apoapsis_km"]))
                d_peri.append(abs(x["periapsis_km"] - y["periapsis_km"]))
    return {"other_coast": other_coast, "counts": counts, "outcomes_differ": differ,
            "episodes_compared": sum(result[n]["episodes"] for n in EVAL_SECTIONS),
            "max_abs_d_apoapsis_km": round(max(d_apo), 2) if d_apo else None,
            "max_abs_d_periapsis_km": round(max(d_peri), 2) if d_peri else None}


def print_cross_check(cc: dict, this_coast: str, log=_log) -> None:
    h = {c: cc["counts"][c]["hardest"] for c in cc["counts"]}
    o = cc["other_coast"]
    log(f"cross-check, {this_coast} against {o}: hardest on target {h[this_coast]['on_target']} / "
        f"{h[o]['on_target']}, stable {h[this_coast]['stable']} / {h[o]['stable']}; outcomes differ in "
        f"{len(cc['outcomes_differ'])} of {cc['episodes_compared']}; max |d apoapsis| "
        f"{cc['max_abs_d_apoapsis_km']} km, |d periapsis| {cc['max_abs_d_periapsis_km']} km")
    if cc["outcomes_differ"]:
        log(f"WARNING: outcomes differ between coasts: {cc['outcomes_differ']}")


def print_evaluation(result: dict, log=_log) -> None:
    for name in EVAL_SECTIONS:
        r = result[name]
        lo, med, hi = r["dv_spent_mps"]
        log(f"{name}: {r['stable_orbits']}/{r['episodes']} stable, {r['on_target_orbits']}/{r['episodes']} "
            f"on target; dV spent {lo:.1f}/{med:.1f}/{hi:.1f} m/s (min/median/max); {r.get('coast')} coast")
        for e in r["per_episode"]:
            orders = ", ".join(f"{b['delivered_mps']:.1f}@{b['t_s']:.0f}s" for b in e["burns"])
            log(f"  start {e['start_vf']:.3f} v_circ | {e['outcome']:9s} | apo/peri {e['apoapsis_km']}/"
                f"{e['periapsis_km']} km | dV {e['dv_spent_mps']:.1f} | to target {e['dv_to_target_mps']} | "
                f"{e['decisions']} decisions, ended by {e['ended_by']} | burns {orders}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ksp_sim.rl.train_helmsman", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--start", choices=("hardest", "grazing"))
    p.add_argument("--reward", choices=REWARDS, help="terminal reward: k10 (C5 link 2) or dv (#40)")
    p.add_argument("--dv-encoding", choices=DV_ENCODINGS,
                   help="u1 -> delta-v above the dead zone: linear (links 2-3), squared (#75 review) or log (#110)")
    p.add_argument("--decisions-max", type=int, help=f"orders per episode (default {DECISIONS_MAX})")
    p.add_argument("--done-output", action="store_true", default=None,
                   help='"done" as a fourth output; u1 orders delta-v only, with no dead zone')
    p.add_argument("--observe-clock", action="store_true", default=None,
                   help="the share of the 4000 s window left, as a 12th observation")
    p.add_argument("--direction-encoding", choices=DIRECTION_ENCODINGS,
                   help="angle (default, u2 alone) or vector: the burn's direction as the 2-vector (u2, u3)")
    p.add_argument("--oversample-class", type=float,
                   help="share of each epoch's starts drawn from those that need lowering: apoapsis > 80 km "
                        "and semi-major axis >= 70 km altitude (#102; default 0, off)")
    p.add_argument("--shaping", choices=SHAPINGS,
                   help="none (default: the terminal reward alone) or potential: each decision earns "
                        "discount * score(after) - score(before) (#111)")
    p.add_argument("--intents", action="store_true", default=None,
                   help="each decision first picks a named intent: lower/raise apoapsis/periapsis, or a free "
                        "burn (the vector action); needs --direction-encoding vector (#107)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--episodes-per-epoch", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--env-seed", type=int)
    p.add_argument("--sigma", type=float)
    p.add_argument("--sigma-final", type=float,
                   help="anneal sigma linearly to this by the last epoch (default: constant sigma)")
    p.add_argument("--coast", choices=COASTS,
                   help="verlet (default, links 1-6) or kepler: the exact orbit above the atmosphere. "
                        "A kepler evaluation is cross-checked with verlet (eval-helmsman-coast-verlet.json)")
    p.add_argument("--evaluate-only", action="store_true", help="evaluate latest.weights.h5 in --run-dir")
    args = p.parse_args(argv)

    if args.evaluate_only:
        from ksp_sim.rl import model as rl_model
        config = HelmsmanConfig(**json.load(open(os.path.join(args.run_dir, "config.json"))))
        eval_name = "eval-helmsman.json"
        if args.coast is not None and args.coast != config.coast:
            # a trained policy flown with another coast: kept apart from its own evaluation
            config = dataclasses.replace(config, coast=args.coast)
            eval_name = f"eval-helmsman-coast-{args.coast}.json"
        model = rl_model.build_model(obs_dim=obs_dim(config.observe_clock), hidden=config.hidden,
                                     layers=config.layers, action_dim=action_dim(config.done_output, config.direction_encoding,
                                                                             config.intents))
        model.load_weights(os.path.join(args.run_dir, "latest.weights.h5"))
    else:
        overrides = {k: v for k, v in vars(args).items()
                     if k in {f.name for f in dataclasses.fields(HelmsmanConfig)} and v is not None}
        config = HelmsmanConfig(**overrides)
        eval_name = "eval-helmsman.json"
        os.makedirs(args.run_dir, exist_ok=True)
        train(config, args.run_dir)
        from ksp_sim.rl import model as rl_model
        model = rl_model.build_model(obs_dim=obs_dim(config.observe_clock), hidden=config.hidden,
                                     layers=config.layers, action_dim=action_dim(config.done_output, config.direction_encoding,
                                                                             config.intents))
        model.load_weights(os.path.join(args.run_dir, "latest.weights.h5"))
    flown = dict(dv_encoding=config.dv_encoding, decisions_max=config.decisions_max,
                 done_output=config.done_output, observe_clock=config.observe_clock,
                 direction_encoding=config.direction_encoding, intents=config.intents)
    result = evaluate(model, coast=config.coast, **flown)
    print_evaluation(result)
    if config.coast == "kepler":
        # The training-coast protocol (C5): every evaluation flown with the exact coast is
        # cross-checked by the same weights flown with Verlet steps, written alongside.
        other = evaluate(model, coast="verlet", **flown)
        _replace_json(other, os.path.join(args.run_dir, "eval-helmsman-coast-verlet.json"))
        result["cross_check"] = compare_coasts(result, other)
        print_cross_check(result["cross_check"], config.coast)
    _replace_json(result, os.path.join(args.run_dir, eval_name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

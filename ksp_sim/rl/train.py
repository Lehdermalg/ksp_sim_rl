"""Train the actor-critic.

    python -m ksp_sim.rl.train --config configs/circularise.toml --run-dir runs/repro-01
    python -m ksp_sim.rl.train --run-dir runs/repro-01 --resume      # continue after a stop

A run directory is self-describing:

    config.json          the fully resolved config
    meta.json            commit, dirty flag, versions, command line, start time
    metrics.csv          one row per epoch
    state.json           epoch and curriculum state, for --resume
    latest.weights.h5    weights after the last completed epoch
    checkpoints/         weights every `save_every` epochs

The optimiser state is not saved, so a resumed run restarts Adam's moment estimates. That is
a small perturbation, but it means a resumed run is not bit-identical to an uninterrupted one.

A run can be killed at any moment (a Colab disconnect, a preempted VM). Each epoch therefore
appends its metrics row, then replaces the weights, then replaces `state.json`; weights and
state are written to a temporary file and moved into place, so neither is ever half-written.
`state.json` is the commit point: `--resume` starts after the epoch it names and first drops
any metrics row past that epoch, and any half-written one. A kill between the weights and the
state replays one epoch from the newer weights; nothing is lost or duplicated.
"""

import argparse
import csv
import datetime as _dt
import gc
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from ksp_sim.environment import curriculum_progress
from ksp_sim.rl.config import TrainConfig
from ksp_sim.rl.rollouts import collect

METRIC_FIELDS = [
    "epoch", "mean_step_reward", "best_step_reward", "mean_return", "max_return", "mean_length",
    "sigma", "curriculum", "policy_loss", "value_loss", "env_steps", "outcomes", "seconds",
]


def _git_meta(path: str = None) -> dict:
    """Commit and dirty flag of the checkout at `path` (default: this package's). Both are
    None when there is no git checkout (a non-editable install): unknown, not "clean"."""
    here = path or os.path.dirname(os.path.abspath(__file__))
    def git(*args):
        try:
            p = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return p.stdout.strip() if p.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None}
    status = git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _replace_json(obj, path: str) -> None:
    """Write `obj` to `path` so that a kill at any moment leaves the old file or the new one,
    never a truncated one."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _replace_weights(model, path: str) -> None:
    """`model.save_weights(path)`, via a temporary file in the same directory. Keras insists
    on the `.weights.h5` suffix, so the temporary name keeps it."""
    tmp = path[: -len(".weights.h5")] + ".tmp.weights.h5"
    model.save_weights(tmp)
    os.replace(tmp, path)


def _trim_metrics(metrics_path: str, last_epoch: int) -> None:
    """Keep the header and the complete rows up to `last_epoch`; drop rows a killed run wrote
    past its last saved state, and a half-written last row."""
    with open(metrics_path, newline="") as f:
        text = f.read()
    rows = list(csv.reader(text.splitlines()))
    header, body = rows[0], rows[1:]
    keep = []
    for r in body:
        if len(r) != len(header):
            continue
        try:
            if int(r[0]) <= last_epoch:
                keep.append(r)
        except ValueError:
            continue
    if len(keep) == len(body) and text.endswith("\n"):
        return
    tmp = metrics_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows([header] + keep)
    os.replace(tmp, metrics_path)


def _log(line: str) -> None:
    # flush: under nohup or a pipe, stdout is block-buffered and a log would stay empty for hours
    print(line, flush=True)


def train(config: TrainConfig, run_dir: str, resume: bool = False, log=_log) -> dict:
    import tensorflow as tf

    from ksp_sim.rl import model as rl_model

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    state_path = os.path.join(run_dir, "state.json")
    metrics_path = os.path.join(run_dir, "metrics.csv")
    latest_path = os.path.join(run_dir, "latest.weights.h5")

    # Seeds Python, NumPy and the backend together. tf.random.set_seed alone does not reach
    # Keras 3's weight initialisers: every run started from different weights.
    tf.keras.utils.set_random_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = rl_model.build_model(hidden=config.hidden, layers=config.layers)
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate, epsilon=1e-7,
                                         clipnorm=config.clipnorm)

    start_epoch, progress_signal, ema = 0, 0.0, 0.0
    if resume:
        state = json.load(open(state_path))
        model.load_weights(latest_path)
        _trim_metrics(metrics_path, state["epoch"])
        start_epoch = state["epoch"] + 1
        progress_signal, ema = state["progress_signal"], state["curriculum_ema"]
        rng = np.random.default_rng([config.seed, start_epoch])
        log(f"resuming at epoch {start_epoch} (curriculum {curriculum_progress(progress_signal):.2f})")
    else:
        if os.path.exists(state_path):
            raise FileExistsError(f"{run_dir} already holds a run; pass --resume or pick a new --run-dir")
        json.dump(config.to_dict(), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
        meta = {
            **_git_meta(),
            "started": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "argv": sys.argv,
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
        }
        json.dump(meta, open(os.path.join(run_dir, "meta.json"), "w"), indent=2)
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(METRIC_FIELDS)

    summary = {}
    for epoch in range(start_epoch, config.epochs):
        t0 = time.time()
        verbose = bool(config.verbose_every) and epoch % config.verbose_every == 0
        batch, stats = collect(
            model, n_episodes=config.episodes_per_epoch, max_steps=config.max_steps, dt=config.dt,
            epoch=epoch, progress_signal=progress_signal, discount_factor=config.discount_factor,
            gae_lambda=config.gae_lambda, base_seed=config.env_seed, sigma=config.sigma,
            sigma_lo=config.sigma_lo, start_alt_m=config.start_alt_m,
            start_other_apsis_alt_m=config.start_other_apsis_alt_m,
            reward_k_scale=config.reward_k_scale, decay_is_crash=config.decay_is_crash,
            atmosphere_reward=config.atmosphere_reward, verbose=verbose,
        )

        obs = tf.constant(batch["obs"])
        actions = tf.constant(batch["actions"])
        old_logp = tf.constant(batch["log_probs"])
        adv = tf.constant(batch["advantages"])
        vtar = tf.constant(batch["value_targets"])
        sigma = stats["sigma"]

        n = int(obs.shape[0])
        p_losses, v_losses = [], []
        passes = config.ppo_passes if config.algo == "ppo" else 1
        step = config.minibatch if config.algo == "ppo" else n
        for _ in range(passes):
            order = rng.permutation(n)
            for start in range(0, n, step):
                idx = order[start:start + step]
                with tf.GradientTape() as tape:
                    p_loss, v_loss = rl_model.losses(
                        model, tf.gather(obs, idx), tf.gather(actions, idx), tf.gather(old_logp, idx),
                        tf.gather(adv, idx), tf.gather(vtar, idx), sigma,
                        algo=config.algo, clip=config.ppo_clip,
                    )
                    loss = p_loss + config.value_coef * v_loss
                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                p_losses.append(float(p_loss))
                v_losses.append(float(v_loss))

        # curriculum: smooth the per-step reward, then ratchet so it never regresses
        ema = (1.0 - config.curriculum_ema) * ema + config.curriculum_ema * stats["mean_step_reward"]
        progress_signal = max(progress_signal, ema)

        row = {
            "epoch": epoch,
            "mean_step_reward": stats["mean_step_reward"],
            "best_step_reward": stats["best_step_reward"],
            "mean_return": stats["mean_return"],
            "max_return": stats["max_return"],
            "mean_length": stats["mean_length"],
            "sigma": sigma,
            "curriculum": curriculum_progress(progress_signal),
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "env_steps": stats["env_steps"],
            "outcomes": json.dumps(stats["outcomes"]),
            "seconds": round(time.time() - t0, 2),
        }
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in METRIC_FIELDS])

        # order matters; see the module docstring. state.json is the commit point, so it goes last
        _replace_weights(model, latest_path)
        if epoch % config.save_every == 0 or epoch == config.epochs - 1:
            _replace_weights(model, os.path.join(run_dir, "checkpoints", f"cp-{epoch:04d}.weights.h5"))
        _replace_json({"epoch": epoch, "progress_signal": progress_signal, "curriculum_ema": ema}, state_path)

        log(
            f"epoch {epoch:4d} | r/step {row['mean_step_reward']:6.3f} (best {row['best_step_reward']:6.3f}) "
            f"| len {row['mean_length']:7.1f} | sigma {sigma:.3f} | curr {row['curriculum']:.2f} "
            f"| loss {row['policy_loss']:+.4f}/{row['value_loss']:.4f} | {stats['outcomes']} | {row['seconds']:.0f}s"
        )
        summary = row
        del batch, obs, actions, old_logp, adv, vtar
        gc.collect()

    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ksp_sim.rl.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="TOML or JSON config; defaults are in ksp_sim/rl/config.py")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--resume", action="store_true", help="continue the run in --run-dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--episodes-per-epoch", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--env-seed", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--sigma-lo", type=float,
                   help="exploration noise once the curriculum is complete (default 0.03)")
    p.add_argument("--sigma", type=float, help="constant exploration noise (default: the schedule)")
    p.add_argument("--reward-k-scale", type=float, help="multiplies both reward k (default 1)")
    p.add_argument("--decay-is-crash", action="store_const", const=True,
                   help="end an episode that runs out of steps on an unstable orbit as a crash")
    p.add_argument("--atmosphere-reward", choices=("none", "gate", "taper"),
                   help="a periapsis in the air: reward 0 (gate) or #27's taper (default none)")
    args = p.parse_args(argv)

    if args.resume:
        config = TrainConfig.load(os.path.join(args.run_dir, "config.json"), epochs=args.epochs)
    else:
        config = TrainConfig.load(
            args.config, epochs=args.epochs, episodes_per_epoch=args.episodes_per_epoch,
            max_steps=args.max_steps, seed=args.seed, env_seed=args.env_seed,
            learning_rate=args.learning_rate, sigma_lo=args.sigma_lo, sigma=args.sigma,
            reward_k_scale=args.reward_k_scale, decay_is_crash=args.decay_is_crash,
            atmosphere_reward=args.atmosphere_reward,
        )
    train(config, args.run_dir, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Plot a run's learning curves from its metrics.csv.

    python -m ksp_sim.rl.plot runs/repro-01            # writes runs/repro-01/curves.png
    python -m ksp_sim.rl.plot runs/a runs/b --out cmp.png   # overlay several runs
"""

import argparse
import csv
import os


def read_metrics(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    cols = {k: [] for k in rows[0]} if rows else {}
    for r in rows:
        for k, v in r.items():
            try:
                cols[k].append(float(v))
            except ValueError:
                cols[k].append(v)
    return cols


def plot(run_dirs, out: str) -> str:
    """Write the learning curves of one or more runs to `out`.

    Drawn on a bare `Figure`, not through pyplot, so no backend is involved: it works headless,
    and in a notebook it leaves the inline backend alone. It used to call
    `matplotlib.use("Agg")`, after which no `plt.show()` in the notebook displayed anything.
    """
    from matplotlib.figure import Figure

    fig = Figure(figsize=(18, 4.5))
    axes = fig.subplots(1, 3)
    for run_dir in run_dirs:
        m = read_metrics(run_dir)
        label = os.path.basename(os.path.normpath(run_dir))
        axes[0].plot(m["epoch"], m["mean_step_reward"], label=label)
        axes[1].plot(m["epoch"], m["policy_loss"], label=f"{label} policy")
        axes[1].plot(m["epoch"], m["value_loss"], alpha=0.5, label=f"{label} value")
        axes[2].plot(m["epoch"], m["mean_length"], label=f"{label} length")
    axes[0].axhline(1.0, color="k", ls=":", label="perfect orbit")
    axes[0].set_title("Reward per step")
    axes[1].set_yscale("symlog", linthresh=1e-3)
    axes[1].set_title("Losses")
    axes[2].set_title("Episode length")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ksp_sim.rl.plot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--out")
    args = p.parse_args(argv)
    out = args.out or os.path.join(args.run_dirs[0], "curves.png")
    print(plot(args.run_dirs, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

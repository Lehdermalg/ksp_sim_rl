# ksp_sim_rl

A 2-D Kerbal-Space-Program-style orbital simulator, and reinforcement-learning agents that fly a
fixed vehicle: three Twin Boar engines, nine Rockomax tanks and a 10 t payload, whose job is to
put that payload into low Kerbin orbit (75 km).

## Quick start

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,viz]"
pytest                                                  # the simulator test suite, no TensorFlow needed
pytest --cov                                            # the same, with line and branch coverage of ksp_sim
python -m ksp_sim.baselines circularise --velocity-factor 0.8 --plot
python -m ksp_sim.baselines mission --plot              # pad -> 75 km orbit, scripted
python -m ksp_sim.vehicle --out vehicle.png            # the parts table and a drawing of the stack
```

The scripted baselines prove each task is flyable before any learner is trusted with it. From
the package, today:

| task | result |
|---|---|
| circularise from 0.8 × v_circ at 75 km | 676.3 / 673.7 km, e = 0.002, 4831 m/s dV left |
| circularise from 1.2 × v_circ | 676.3 / 673.8 km, e = 0.002, 4802 m/s dV left |
| launch from the pad | 675.0 / 675.0 km, e = 0.0001, one stack with three nose cones, nothing dropped (#44), 1602 m/s dV left |

## Colab

[`notebooks/ksp_sim_v21.ipynb`](notebooks/ksp_sim_v21.ipynb) installs this repository and calls
the package: tests, scripted baselines, training with a live plot, evaluation. It keeps runs on
Google Drive so a disconnected runtime can resume. Set `BRANCH` in its first cell to try a pull
request before it is merged.

## Training

```
pip install -e ".[rl,viz]"
python -m ksp_sim.rl.train --config configs/circularise.toml --run-dir runs/my-run
python -m ksp_sim.rl.plot runs/my-run                  # -> runs/my-run/curves.png
python -m ksp_sim.rl.evaluate runs/my-run --plot       # sigma = 0, 4000 steps, hardest starts
```

Each run directory holds the resolved config, the commit it ran from, per-epoch metrics, the
latest weights and periodic checkpoints. A stopped run continues with `--resume`.

**Before a run, write down what you expect** (in the PR, the issue or `private/`), and score it
afterwards. **Change one variable per comparison**: same seeds, one setting different.

### How long it takes

The network is small and the environment calls it once per simulated second, so this is
CPU-bound; a GPU does not help (set `CUDA_VISIBLE_DEVICES=""`). On a 2-vCPU machine, early
epochs take ~17 s; once episodes run their full 1200 steps, about a minute. Reaching the
notebook's 0.99 reward/step (epoch ~280) is therefore **4–5 hours**. Episodes run one after
another, so more cores do not shorten it yet.

### Running it somewhere else

Any Linux machine or cloud VM with Python 3.11+:

```
git clone https://github.com/Lehdermalg/ksp_sim_rl && cd ksp_sim_rl
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[rl,viz,test]"
pytest                                                   # 101 tests, ~10 s
mkdir -p runs && nohup python -m ksp_sim.rl.train --config configs/circularise.toml \
      --run-dir runs/repro-01 --seed 1 --env-seed 100000 > runs/repro-01.log 2>&1 &
tail -f runs/repro-01.log
```

If the machine stops, start the same command with `--resume` instead of the config. Copy the
run directory back (`scp -r`, or `gsutil cp -r` on Google Cloud): `runs/` is gitignored on
purpose; results go into PRs as numbers and plots, not as checkpoints.

## The package: `ksp_sim/`

| module | what it is |
|---|---|
| `planet`, `parts`, `rocket` | the simulator; steering authority comes from the engine gimbal (Twin Boar 1.5°) and reaction wheels over the moment of inertia, so it falls with the throttle and rises as the tanks empty |
| `controls` | the action space: throttle and pitch rate, both rates rather than setpoints |
| `reward`, `environment` | episodes, curriculum, observations; any callable `obs -> (mu, value)` can drive it |
| `vehicle` | the build: three towers of parts, the payload, and a naive drawing to check them against the craft (#44) |
| `baselines` | scripted controllers for circularisation and the full mission |
| `rl/` | actor-critic network and PPO losses (`model`, the only TensorFlow import), GAE (`advantages`), rollouts, config, and the `train` / `evaluate` / `plot` commands |

## The original modules

| path | what it is |
|---|---|
| `planet.py`, `ship_part.py`, `rocket.py`, `physics.py`, `maths.py`, `constants.py` | the simulator |
| `environment.py`, `reward.py` | a `gym` environment around it |
| `agents.py`, `training.py`, `learning/*/main.py` | the DQN line: discrete throttle and angle deltas, replay buffers, a two-agent variant |
| `notebooks/archive/` | the earlier notebooks: v18 as committed, the newer v18 from Colab, and v20 (the source of `ksp_sim/`) |
| `test/` | flight scripts and rocket tests |

## Work in progress

The work is split into branches, each with its own issue, merged into `main` one at a time:

| # | branch | purpose |
|---|---|---|
| 0 | `chore/repo-hygiene` | stop tracking training artefacts, fix requirements, project rules |
| 1 | `fix/periapsis-sign` | `calculate_ra_rp` returns a negative periapsis for every bound orbit |
| 2 | `sim/package` | the simulator as an installable, tested package (`ksp_sim/`) |
| 3 | `rl/ppo` | PPO actor-critic with train / evaluate entry points |
| 4 | `ci` | tests on every push |
| 5 | `notebook/v21` | a thin Colab notebook on top of the package |

## Training artefacts

Experience buffers and checkpoints are no longer tracked (`.gitignore`). The ones committed
before are still in the history. **Pulling `main` after this change deletes them from your
working copy**, so copy them somewhere else first if you still need them; or restore any of them
later with

```
git checkout 1d5ffb1 -- learning/orbital_drop_one_agent/experience_buffers \
    learning/orbital_drop_one_agent/training/checkpoints training/checkpoints
```

## Setup for the original modules

```
pip install -r requirements.txt
python -m unittest discover test
```

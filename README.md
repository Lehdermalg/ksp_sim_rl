# ksp_sim_rl

A 2-D Kerbal-Space-Program-style orbital simulator, and reinforcement-learning agents that fly a
fixed vehicle: three Twin Boar engines, nine Rockomax tanks and a 10 t payload, whose job is to
put that payload into low Kerbin orbit (75 km).

## Current layout

| path | what it is |
|---|---|
| `planet.py`, `ship_part.py`, `rocket.py`, `physics.py`, `maths.py`, `constants.py` | the simulator |
| `environment.py`, `reward.py` | a `gym` environment around it |
| `agents.py`, `training.py`, `learning/*/main.py` | the DQN line: discrete throttle and angle deltas, replay buffers, a two-agent variant |
| `HOML_v3_KSP_SIM_18_reinforcement_learning.ipynb` | the notebook line (policy gradient), Colab |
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

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

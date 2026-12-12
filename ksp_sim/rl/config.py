"""Training configuration: one dataclass, loaded from a TOML file and overridable from the CLI.

Every run writes the fully resolved config next to its metrics, so a result can always be
traced back to the exact settings it came from.
"""

import dataclasses
import json
import tomllib
from dataclasses import dataclass


@dataclass
class TrainConfig:
    # --- task ---
    max_steps: int = 1200          # 1200 s at dt=1 is ~0.65 of an orbit; plenty to circularise
    dt: float = 1.0

    # --- rollouts ---
    epochs: int = 400
    episodes_per_epoch: int = 16
    seed: int = 9171               # network init and mini-batch shuffling
    env_seed: int = 0              # episode seeds are env_seed + 1000 * epoch + episode

    # --- algorithm ---
    algo: str = "ppo"              # "ppo" | "reinforce"
    discount_factor: float = 0.99  # horizon ~100 steps; keeps value targets O(10)
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_passes: int = 6
    minibatch: int = 512
    value_coef: float = 0.5

    # --- optimiser ---
    learning_rate: float = 2.0e-3  # 3e-4 pinned reward/step at ~0.165 for 18 epochs; see README
    clipnorm: float = 0.5

    # --- network ---
    hidden: int = 64
    layers: int = 2

    # --- curriculum ---
    curriculum_ema: float = 0.3    # smoothing of the per-step reward that drives the curriculum
    sigma_lo: float = 0.03         # exploration noise once the curriculum is complete; it falls
                                   # from 0.12 to here with curriculum progress (FINDINGS C1 link 5)

    # --- fixed conditions (#28): each, when set, replaces what the curriculum would choose ---
    # The curriculum and sigma both read the reward (FINDINGS C1, L1), so a reward comparison is
    # one variable only with the start and sigma fixed.
    start_alt_m: float = None      # a fixed start, horizontal at this altitude (one apsis)
    start_other_apsis_alt_m: float = None  # the other apsis of that start; None = circular
    sigma: float = None            # constant exploration noise in place of the schedule
    reward_k_scale: float = 1.0    # multiplies both reward k: width ~213 km / sqrt(scale)
    decay_is_crash: bool = False   # a step-limit end on an orbit that is not stable is a crash
    atmosphere_reward: str = "none"  # a periapsis in the air: "none", "gate" (reward 0) or
                                     # "taper" (#27's linear taper), FINDINGS C1 link 11

    # --- bookkeeping ---
    save_every: int = 20
    verbose_every: int = 25        # print one line per episode every N epochs (0 = never)

    @classmethod
    def load(cls, path: str = None, **overrides) -> "TrainConfig":
        values = {}
        if path:
            if path.endswith(".json"):
                values = json.load(open(path))
            else:
                with open(path, "rb") as f:
                    values = tomllib.load(f)
        values.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**values)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

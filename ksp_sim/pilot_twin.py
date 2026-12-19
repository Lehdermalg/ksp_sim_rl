"""Twin trajectories (#129): the learned pilot's score for one order, as the difference it makes
to the whole episode's outcome against the scripted turn-first pilot flying the same order.

An episode is first flown plainly: the helmsman's orders, every one by `ScriptedPilot`, with a
deep copy of the episode before each decision (`fly_plain`). One order k is then picked among
those the plain run flew, and two branches are flown from the copy before decision k (`branch`):
- learned: the learned pilot flies order k, `ScriptedPilot` every later one;
- scripted: `ScriptedPilot` flies order k and every later one.
Up to decision k the two are the same episode: the copy. After k only the helmsman, which sees
each branch's own state, and the physics act. Without a perturbation of order k the scripted
branch is the plain run itself, so it is not flown again (`branch` with `ScriptedPilot` from the
copy reproduces the plain run bit for bit: `tests/test_pilot_twin.py`).

Both branches run to the episode's end and are priced in m/s by `outcome_cost_mps`: the Δv the
vehicle spent, and, if the episode did not end on target, `MISS_MPS` and the Δv still needed to
put the final orbit on target (`helmsman.dv_to_target_mps`; `DV_MAX_MPS` for a crash or an orbit
that is not bound). The order's score is `twin_score`: the scripted branch's cost minus the
learned branch's, over `SCALE_MPS`, clipped to +-`CAP`. Positive: the learned pilot did better
than turn-first would have, from the same state, on the same order.
"""

import copy

import numpy as np

from ksp_sim.helmsman import DV_MAX_MPS, dv_to_target_mps, fly
from ksp_sim.pilot import ScriptedPilot

MISS_MPS = 100.0   # an episode not on target costs this on top of its Δv to target
SCALE_MPS = 100.0  # the score's unit: 100 m/s of cost difference is 1
CAP = 3.0          # |score| at most this: a crash against a pass is -CAP


class FlownLog(ScriptedPilot):
    """`ScriptedPilot`, noting the decision index of every order it flies with Δv > 0."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.flown = []

    def fly(self, episode, nu, dv_mps, angle_rad):
        flight = super().fly(episode, nu, dv_mps, angle_rad)
        if flight is not None and dv_mps > 0.0:
            self.flown.append(episode.decisions - 1)
        return flight


class OneOrder:
    """Flies the next order with `first` (the order changed by `dv_factor` and `dangle_rad`) and
    every later one with `ScriptedPilot`."""

    def __init__(self, first, dv_factor: float = 1.0, dangle_rad: float = 0.0):
        self.first, self.rest = first, ScriptedPilot()
        self.dv_factor, self.dangle_rad = dv_factor, dangle_rad
        self.used = False

    def fly(self, episode, nu, dv_mps, angle_rad):
        if not self.used:
            self.used = True
            return self.first.fly(episode, nu, dv_mps * self.dv_factor, angle_rad + self.dangle_rad)
        return self.rest.fly(episode, nu, dv_mps, angle_rad)


def fly_plain(episode, order_policy):
    """Fly `episode` to its end with `FlownLog` as its pilot (set here), keeping a deep copy of the
    episode and the helmsman's action before each decision. Returns (copies, flown): copies[i] is
    (episode before decision i, its action); flown, the decisions whose order was flown."""
    if episode.coast != "verlet":
        raise ValueError(f"a pilot needs coast 'verlet', not {episode.coast!r}")
    episode.pilot = FlownLog()
    copies = []
    while not episode.done:
        action = order_policy(episode)
        copies.append((copy.deepcopy(episode), action))
        episode.step(action)
    return copies, list(episode.pilot.flown)


def branch(before, action, first_pilot, order_policy, dv_factor: float = 1.0, dangle_rad: float = 0.0):
    """From a copy of the episode before a decision (left unchanged), that decision's order flown
    by `first_pilot` (changed by `dv_factor`, `dangle_rad`), every later one by `ScriptedPilot`,
    to the episode's end. Returns the branch's episode."""
    episode = copy.deepcopy(before)
    episode.pilot = OneOrder(first_pilot, dv_factor, dangle_rad)
    episode.step(action)
    return fly(episode, order_policy)


def outcome_cost_mps(episode) -> float:
    """What the episode's end cost, in m/s: Δv spent, plus `MISS_MPS` and the Δv still needed to
    the target if it is not on target (`DV_MAX_MPS` for a crash or an orbit not bound)."""
    ship = episode.ship
    cost = float(ship.dv_spent_mps)
    if episode.outcome == "on_target":
        return cost
    to_go = DV_MAX_MPS if ship.crashed else float(dv_to_target_mps(ship, episode.planet, episode.target_alt_m))
    return cost + MISS_MPS + to_go


def twin_score(learned_episode, scripted_episode) -> float:
    """(scripted cost - learned cost) / SCALE_MPS, clipped to +-CAP."""
    diff = outcome_cost_mps(scripted_episode) - outcome_cost_mps(learned_episode)
    return float(np.clip(diff / SCALE_MPS, -CAP, CAP))

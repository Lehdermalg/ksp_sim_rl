"""Fly a fixed set of episodes and print every recorded state exactly (repr of floats), so that
two trees can be compared with `cmp`. A change meant to leave the physics alone (a speed-up, a
refactor) must give identical output.

    cd <tree A> && PYTHONPATH=. python tools/trajectory_fingerprint.py > /tmp/a.txt
    cd <tree B> && PYTHONPATH=. python tools/trajectory_fingerprint.py > /tmp/b.txt
    cmp /tmp/a.txt /tmp/b.txt

Covered: the scripted helmsman (linear/cap 5/k10 and squared/cap 10/dv) on Gate 0a's starts and
the grazing start; 40 episodes of random orders (crashes, and dry tanks: asserted); the scripted
mission from the pad at dt 0.5 and 2 s (atmosphere); the flat environment's scripted episodes.

Not covered: staging. The frozen vehicle drops nothing (no part is `jettison_when_empty`,
`ksp_sim/vehicle.py`), so every record has 15 parts and no staged mass; `tests/test_sim_speed.py`
stages a test vehicle through `jettison_empty_stages` instead.
"""
import hashlib, os, sys
import numpy as np
import ksp_sim
from ksp_sim.rl.train_helmsman import new_episode
from ksp_sim.helmsman import fly, scripted_order, ACTION_DIM
from ksp_sim.baselines import run_scripted_mission, run_scripted_episode

# L5: the package must come from this tree, not from an installed copy
assert os.path.realpath(ksp_sim.__file__).startswith(os.path.realpath(os.getcwd())), ksp_sim.__file__

def ship_state(s):
    return (tuple(map(float, s.position_m)), tuple(map(float, s.velocity_mps)), s.dv_spent_mps,
            s.total_mass_kg, s.total_lf_u, s.total_ox_u, s.total_dry_mass_kg, s.r_apoapsis,
            s.r_periapsis, s.eccentricity, s.current_alt_m, s.attitude_rad, s.crashed,
            s.staged_mass_kg, len(s.part_list))

out = []
def rec(tag, x):
    out.append(f"{tag} {x!r}")

# 1. scripted helmsman, both settings, Gate 0a's starts and the grazing start
for enc, cap, rew in (("linear", 5, "k10"), ("squared", 10, "dv")):
    for start, seeds in (("hardest", range(424242, 424250)), ("grazing", [424242])):
        for sd in seeds:
            ep = new_episode(start, sd, reward=rew, dv_encoding=enc, decisions_max=cap)
            policy = lambda e: (rec(f"h-{enc}-{start}-{sd} t={e.t!r}", ship_state(e.ship)), scripted_order(e))[1]
            ep = fly(ep, policy)
            rec(f"h-{enc}-{start}-{sd} end t={ep.t!r} R={ep.reward()!r}", (ship_state(ep.ship), ep.outcome, ep.burns))

# 2. random orders: crashes, partial burns, dry tanks, escapes
rng = np.random.default_rng(7)
dry = 0
for k in range(40):
    ep = new_episode("hardest" if k % 2 else "grazing", 500000 + k, reward="dv", dv_encoding="squared", decisions_max=10)
    def policy(e, k=k):
        rec(f"r-{k} t={e.t!r}", ship_state(e.ship))
        a = rng.uniform(0.0, 1.0, ACTION_DIM)
        if k % 5 == 0:  # full-size (u1, the delta-v) and prograde (u2): in a random direction
            a[1], a[2] = 1.0, 0.5  # they crash after 1-2 orders, long before the tanks are dry
        return a
    ep = fly(ep, policy)
    dry += ep.ship.total_lf_u <= 1e-9 or ep.ship.total_ox_u <= 1e-9
    rec(f"r-{k} end t={ep.t!r} R={ep.reward()!r}", (ship_state(ep.ship), ep.outcome))

assert dry >= 1, "no random-order episode ended with a dry tank"
rec("random-order episodes ending with a dry tank", dry)

# 3. the scripted mission from the pad (atmosphere), and the flat environment
for dt in (0.5, 2.0):
    env = run_scripted_mission(dt=dt, record=False, verbose=False)
    h = hashlib.sha256(repr([float(r) for r in env.episode_rewards]).encode()).hexdigest()
    rec(f"mission dt={dt} {env.terminated_reason} rewards={len(env.episode_rewards)} {h}", ship_state(env.ship))
for vf, thr in ((0.8, None), (1.2, None), (0.95, 100.0)):
    env = run_scripted_episode(velocity_factor=vf, record=False, verbose=False, throttle_override=thr)
    h = hashlib.sha256(repr([float(r) for r in env.episode_rewards]).encode()).hexdigest()
    rec(f"flat vf={vf} thr={thr} {env.terminated_reason} {h}", ship_state(env.ship))

print("\n".join(out))

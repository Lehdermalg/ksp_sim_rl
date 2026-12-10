# Findings: what we have learned, as chains

This file condenses what the issues, PRs and runs established, so that the next piece of work
starts from it instead of rediscovering it. It holds the reasoning; the evidence stays in the
issues and PRs it links to.

## How it works
- **A chain is one question**, followed from observation to decision. Each link has a status:
  - `observed`: measured, with scope;
  - `hypothesis`: a proposed cause, with the check that would refute it;
  - `predicted`: written before the run;
  - `supported` or `refuted`: scored afterwards;
  - `superseded`: replaced by a later link.
- **Refuted links stay.** A failed prediction is a result, and it stops the same idea being
  tried twice.
- **Every claim links to its evidence**: an issue, PR, commit, config, seeds, and the number of
  episodes. Numbers obey CLAUDE.md's Results rules.
- **Whoever closes a loop updates the chain in the same PR**: a run scored, an issue fixed, a
  hypothesis checked. Reviewers check that it did.
- **Lessons are the condensed part.** When a lesson holds across two chains, it is promoted to
  a rule in CLAUDE.md, and the lesson points to it.
- **Open questions** at the end of each chain are the queue. Pick work from there.
- **Lesson numbers are permanent.** A new lesson gets the next number, in the chain it came from.

---

## C1. Why does PPO on the circularisation task fail on most seeds? (#28)

1. `observed`: 6 seeded runs (#20: Euler and Verlet, seeds 1–3, `configs/circularise.toml`,
   400 epochs). **2 of 6 hold ≥ 0.95 training reward per step to the end.** In evaluation
   (8 episodes, hardest starts, 4000 steps, σ 0), those two fly 1/8 stable orbits each, and the
   other four 0/8. There are two failure modes: "engine never lights" and "engine stays on".
   The training reward does not predict evaluation. The two differ in length (1200 → 4000
   steps) and in σ (0.03 → 0); the starts are the same once the curriculum saturates.
   (#20, #28)
2. `observed`: the epoch-44 checkpoint of `seed=1, env_seed=100000` parks 7 of 8 episodes at
   ra/rp ≈ 745/646 km radius, a periapsis 46 km up. The throttle is on for the whole second
   half, and 0/8 count as stable. The reward accepts decaying orbits: by the notebook's own
   0.994 reward/step, a periapsis as low as ~53 km passes. (#16)
3. `predicted` → `refuted`: a taper on periapses inside the atmosphere would give ≥ 4/8 stable
   orbits per seed. Result: 0, 8 and 0 of 8. Seed 2's eight orbits are stable but at
   119–200 km periapsis.
   - The failing taper runs escaped with the throttle open: 8/8 episodes in seed 1, and 4/8 in
     seed 3, whose other 4 crashed.
   - Their throttle-on shares in the second half were 1.00 and 0.51.
   
   (#27, comment 2026-12-10)
4. `observed`: the reward's 1/e width is ~213 km in semi-major axis. A trajectory into the ground
   (75/0 km) scores 0.905, and 75/40 km scores 0.979. The colab-era reward was 10× narrower,
   ~21 km, and was widened because the policy could not find it. (#28 comment)
5. `hypothesis`: **curriculum saturation.** Curriculum progress = reward / 0.8, ratcheted, and σ
   follows it down to 0.03. σ is a linear function of the same ratcheted signal
   (`exploration_sigma`), so it reaches its floor one epoch after the curriculum saturates, by
   construction. A wide reward therefore completes the curriculum before the skill
   exists. Then σ = 0.03 plus the throttle dead-zone (≤ 0.1 off, ≥ 0.9 full) leaves no
   throttle gradient, and the ratchet makes that permanent.
   **Check:** on the failed runs, see whether curriculum = 1 and σ = floor before the failure,
   and whether the throttle mean sits > 2σ inside a dead-zone. (#28 comment)

   **5a. `observed`, not discriminating:**
   - **Data:** `metrics.csv` of nine runs, `configs/circularise.toml`, 400 epochs × 16
     episodes:
     - #20's six: Euler at `18ffacc`, Verlet at `9fafcdd`, seeds 1–3;
     - #27's three taper runs at `eee52c7`, seeds 1–3.
   - **Failure** = the first 10-epoch mean below 0.5 after the run's best 10-epoch mean.
   - **What it shows:**
     - In all 7 runs that fail, the curriculum saturates (≥ 0.998) *before* the failure, 10 to
       236 epochs before. This check could hardly have come out otherwise: the curriculum
       saturates once the reward's EMA touches ~0.8, and 6 of the 7 failing runs peak at
       ≥ 0.79 before they fail.
     - The 2 runs that hold also saturate, at epochs 66 and 48. So saturation is not a
       sufficient cause.

   (#33 reviews by the laptop session)

   **5b. `hypothesis`, open:** the throttle mean sits more than 2σ inside a dead-zone in the
   failed runs. It is checked with link 6, since both load the same weights.
6. `hypothesis`: **escape loophole.** An escape is bootstrapped from the critic, though its
   future reward is ~0, so "engine stays on" can look worthwhile.
   **Check:** V(`final_obs`) on escaped episodes against ~0.5. (#31)
7. `hypothesis`, untested: learning rate, KL early stop, value normalisation. Lower priority
   than 5 and 6.

**Lessons**
- **L1.** The curriculum and σ are driven by the reward, so a reward change also changes the
  curriculum's speed and the exploration. A reward comparison is then not one variable (link 3
  was confounded).
- **L2.** A reward wide enough to be found everywhere does not separate success from failure; a
  narrow one is not found.

**Open:**
- check 5b, then check 6;
- **a check of link 5 that could discriminate:** change one variable after saturation (a σ floor
  of 0.06, or the curriculum capped at 0.9). Run it on 3 seeds named before training, and score
  the failures against 7/9. It may be unnecessary after 5b and 6;
- then #28's points 1–3 as one-variable runs on ≥ 3 seeds named before training. Two of them
  are still `hypothesis`: "drive the curriculum by a fixed skill measure" (from L1) and "a sum
  of a wide and a narrow term" (from L2);
- then repeat link 3.

## C2. Is the scripted baseline a sound proof of the simulator? (CLAUDE.md, Verification)

1. `observed` → fixed: semi-implicit Euler faked e ≈ 1e-3 on a circular orbit. Velocity Verlet,
   with the propellant drawn between the half-kicks, is second order under thrust. (#17, #20)
2. `observed` → fixed: 11–12 radial correction burns in orbit. Apsis trims give 2 burns, ra/rp
   75.06/74.93 km. (#18, #21)
3. `observed` → fixed: at dt 1 the attitude loop never settled and the mission ran dry. With a
   braking curve that knows dt, the mission flies at dt 0.1–2.0 with 2 burns. Rechecked on
   `main` at `8dd7d04`, seed 0, at dt 0.1, 0.2, 0.5, 1.0 and 2.0:
   - 2 burns in orbit at each dt;
   - ra/rp 75.04–75.06 / 74.94–74.97 km;
   - 2699–2702 m/s left.

   (#22, #25; #33 review)
4. `observed`: from above target, the velocity law costs 3–7× the Hohmann Δv. From an 85 km
   circular orbit it drives the periapsis to ~63 km, into the air. Handing over to the trims
   once the periapsis clears the atmosphere costs the Hohmann amount (16.9 m/s against
   ≈ 17 m/s). (#21 review, #26 re-review)
5. `observed`: the overhead costs propellant, not orbits. On `evaluate`'s hardest starts (dt 1,
   4000 steps, σ 0, `main` at `8dd7d04`), the scripted controller ends with both apsides within
   ±5 km of 75 km:
   - 8/8 on `evaluate`'s seeds 424242–424249, using 73–253 m/s;
   - 64/64 on seeds 1000–1063, using 114–358 m/s.

   This is the scripted bar for Gate 0a (`ROADMAP.md`). Measured by the laptop session and
   reproduced by the cloud session. (#33 review)

**Lessons**
- **L3.** Every controller fix was found by sweeping dt and the starting states, not by the
  default case the tests flew. Review sweeps belong in the tests.

**Open:** #38, handing over to the trims once the periapsis clears the atmosphere. It also
matters for #29 and Gate 0a: the scripted bar should not carry a 3–7× overhead in the part it
controls.

## C3. What does the cheapest ascent look like, and can a learner find a cheaper one? (#7, #29, #30)

1. `observed`: the owner's spreadsheet was used to choose the in-game ascent, and the resulting
   flights saved fuel in KSP. Its model has constant errors:
   - drag area 12× ours in the flight sheets, 4× in the summaries;
   - drag loss computed as a·g instead of a·t;
   - no −v_h·v_v/r term.

   The approach (an approximate minimum, then checked in the game) worked anyway. (The
   spreadsheet analysis is summarised in #29; discussed with the owner on 2026-12-10.)
2. `observed`: in `ksp_sim`, drag is negligible for this vehicle. The scripted ascent loses
   18 m/s to drag, and the peak drag is 3 % of g. Full throttle is right. (`66d8abe`, dt 0.5)
3. `observed`, outside work, not reproduced: in a Python rebuild of the sheet with our drag
   area, the best cosine pitch program costs ~3390 m/s. The scripted mission costs ~3450 m/s
   and the in-game schedules ~3600–3750 m/s. (#29)
4. `observed`: with the current reward, saving 210 m/s is worth less than reaching orbit one
   second earlier, so a cheaper trajectory with a longer coast scores worse. (#30)

**Lessons**
- **L4.** "Can RL find something cheaper?" needs a bar from the same simulator: the best
  scripted solution. It also needs a reward in which the saving is worth something.

**Open:** #29 (baseline), then #30 (reward and horizon), after C1 is stable.

## C4. Process lessons (from mistakes, ours included)

- **L5.** A review harness run as `python script.py` imports the *installed* package, not the
  worktree. Set `PYTHONPATH` to the worktree and print `ksp_sim.__file__`. One review sweep ran
  against `main` by mistake and was caught only because the numbers looked like the old
  controller's.
- **L6.** GitHub closing keywords work inside sentences: "does not close #16" closed #16 two
  seconds after #20 merged. It has been reopened. Write issue references in PR bodies without
  closing verbs unless closing is meant.
- **L7.** Headless runs that set `MPLBACKEND=Agg` hide backend bugs. Run notebooks with their
  normal backend. (#19 comment)
- **L8.** Predictions get scored even when they fail. This happened twice so far: #17's burn
  count and #27's stable orbits.

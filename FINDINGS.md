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

   **5b. `observed`: supported for "engine never lights", refuted for "engine stays on".**
   - **Question:** does the throttle mean μ sit more than 2σ inside a dead-zone in the failed
     runs, that is μ ≤ 0.04 or μ ≥ 0.96 at σ 0.03?
   - **Data:** the same nine runs' final weights, each loaded with the code that trained it.
     16 episodes per policy under training conditions (hardest starts, σ 0.03, 1200 steps),
     seeds 777000–777015; μ is read on every 10th state.
   - **Engine never lights:** Verlet s2, Euler s3 and Euler s2 are deep in "off" in 100 %,
     100 % and 92 % of states, including the ones that need a burn, since 15 of 16 episodes
     crash. Taper s3, which crashes and escapes, is deep in "off" in 70 %.
   - **Engine stays on:** Verlet s1 escapes at a median μ of 0.61, nowhere near a dead-zone.
     Taper s1's median is 0.95, but only 28 % of its states are deep in "full". These policies
     choose to burn.
   - **Deep in "off" is also what a good orbit looks like:** Euler s1, which holds its orbit, is
     there in 95 % of states. The trap is not being in the zone; it is being unable to leave it
     when a burn is needed.

   (#28 comment 2026-12-10)
6. `hypothesis` → checked, **supported in one run, contradicted in one**; fixed in #37.
   - **Hypothesis:** an escape was bootstrapped from the critic, though its future reward is
     W_ALIVE/(1 − γ) = 0.5. So "engine stays on" could look worthwhile.
   - **Check:** take the critic from the checkpoint before a run turned to escaping, and score
     V(`final_obs`) on the escapes of the checkpoint after it. 16 episodes per pair at hardest
     starts, σ 0.03, 1200 steps, seeds 777000–777015, each with the code that trained it.
   - **Taper s1** (cp 40 → 60, `eee52c7`): 16/16 episodes escape, valued at 15.4 (14.2–16.4)
     against 0.5. This is clean support.
   - **Taper s3** (cp 280 → 300): 11 crash, 4 time out, 1 escapes, valued at 44.1. This is
     consistent with the hypothesis but rests on one episode. At this turn the policy mostly
     crashes, so the overvalued escape cannot be what drove the failure.
   - **Verlet s1** (cp 240 → 260, `9fafcdd`): 16/16 escape, valued at −3.1 (−5.8 to −0.4).
     This contradicts the hypothesis: the run turned to escaping while its critic undervalued
     escapes.
   - **Final weights:** calibrated in every run (0.52–0.75).
   - **Fix:** #37 makes an escape terminal at value 0. Only the step limit is bootstrapped.
     Escape (0) still ranks above crash (−5); #31 deliberately left out a penalty.
   - **Open:** Verlet s1's escape at partial throttle is still unexplained.

   (#31, #37 and its reviews; both numbers reproduced independently in review 2)
7. `hypothesis`, untested: learning rate, KL early stop, value normalisation. Lower priority
   than 5.
8. `predicted` → not refuted (scored below): **#37 alone does not change how often a run turns to
   escaping.**
   - **Run:** `configs/circularise.toml` at #37's merge commit, seeds 1–3 (`env_seed` 100000,
     200000, 300000), 400 epochs × 16 episodes.
   - **Control:** #20's Verlet arm at `9fafcdd`. Since then `main` has changed no training
     code but #37, so this is one variable.
   - **Measure:** the escape share of training episodes over epochs 100–399, read from
     `metrics.csv` `outcomes`. Before #37: 0.48, 0.00 and 0.00, so 1 of 3 runs turned to
     escaping (> 0.2), and that run is Verlet s1, which link 6 does not explain.
   - **Prediction:** again at most 1 of 3 runs has an escape share > 0.2. "Engine never
     lights" (5b) is untouched, so at least 1 of 3 still fails by link 1's definition.
   - **Scoring:** with 1 of 3 before, this can be refuted (2 or 3 runs turn to escaping) but
     not confirmed. These three runs are also the control arm for #28's one-variable changes.
     The Verlet arm at `9fafcdd` no longer is, because every run after #37 differs from it from
     epoch 0.
   - **Next variable:** if "engine stays on" escapes persist, a small escape penalty is the
     next one-variable change.

   **Scored: not refuted.**
   - **Runs:** `5b9f7c7`, local `runs/l8-s1..3`, each configuration identical to its #20
     Verlet counterpart.
   - **Escape share over epochs 100–399:** 0.21, 0.00 and 0.00, so 1 of 3 runs is above 0.2,
     as before. Seed 1's 0.21 is marginal: it fails at epoch 81 into crashes, escapes in up to
     0.64 of episodes over epochs 200–274, and returns to crashes after.
   - **Failures:** 2 of 3 runs never reach 0.95. Seed 1 peaks at 0.875 (epoch 69) and fails at
     epoch 81; seed 2 peaks at 0.651 (epoch 56) and fails at epoch 77. Seed 3 first reaches
     0.95 at epoch 282 and holds 0.977 to the end.
   - **Evaluation** (8 episodes, hardest starts, 4000 steps, σ 0):
     - seed 1: 0/8 stable, all crash, throttle on ≤ 16 % of the second half;
     - seed 2: 0/8 stable, 6 crash and 2 decay with the engine off (periapsis 52 and 65 km);
     - seed 3: 4/8 stable at periapsis 76–108 km, none within ±5 km of 75 km. The other 4
       coast at periapsis 50–66 km, inside the atmosphere, with the engine off.
   - **Before #37** (#20's Verlet arm): 0/8, 0/8 and 1/8. That is 1/24 before and 4/24 after,
     all 4 from one seed. A run diverges from its control from epoch 0, so this is not a
     per-seed effect, and three seeds cannot separate it from the spread.
   - **What it means:** the fix did not make escaping more common, and it did not make the
     task solved. The failures after #37 end in crashes with the engine mostly off: "engine
     never lights" (5b).
   - **Not the control for #28's changes** (superseding the plan above). All of these runs, and
     every run before them, flew the vehicle that dropped its empty tanks. #46 made it one
     stack. The result for link 8 stands, because both sides flew the same vehicle.
   - **What #46 does to these runs:** their final weights, evaluated on `main` at `b3868fd`
     against `5b9f7c7`, give the same stable counts (0, 0 and 4 of 8), and 13 of the 24
     episodes are bit-identical. The other 11 end with 0.2–1.2 km/s less Δv left. In
     training, a burn now costs more propellant, which the reward's fuel term counts, so a run
     diverges. A new control arm is needed on the final vehicle: link 9.

   **5c. `observed`: a failure without saturation** (from link 8's runs). Seed 2's curriculum
   peaks at 0.82 and σ never falls below 0.046, yet the run fails at epoch 77. Before #37, 5a
   found all 7 failures came after saturation; this one does not. So saturation is not
   necessary for failure, and a σ floor raised to 0.06 alone (link 9) would not have covered
   this run. **A second instance:** link 9's sig06-s2. Its curriculum peaks at 0.762, σ stays
   ≥ 0.074, it fails from epoch ~59 and it never burns.
9. `predicted` → scored, **7 of 9 hold; the σ floor is not adopted.** These are the new control
   arm on the frozen physics and link 5's check with a σ floor of 0.06.
   - **Runs:**
     - `configs/circularise.toml`, seeds 1–3 (`env_seed` 100000, 200000, 300000), 400 epochs
       × 16 episodes.
     - **Control** at `05e1f1a`: one stack with nose cones, inertial attitude. Local
       `runs/ctrl-s1..3`.
     - **σ floor** at `70ba2ac` = `05e1f1a` + `sigma_lo` (#52), with `--sigma-lo 0.06`. Local
       `runs/sig06-s1..3`.
     - Predictions were written before the runs (#28 comment 2026-12-11).
   - **Terms used here:**
     - **decay:** `evaluate` has no such outcome. Here, as in link 8's seed 2, it means a
       `timeout` with the periapsis below 70 km.
     - **fail:** link 1's definition. A failure epoch is the **first** epoch of the first
       10-epoch window whose mean falls below 0.5; counted by the window's last epoch, add 9.
     - **hold:** #28 uses it for ≥ 4/8 stable orbits in evaluation, and by that measure none of
       these six runs holds. A run that merely does not fail is called that.
   - **Evaluation** (8 episodes, hardest starts, 4000 steps, σ 0; periapses below are altitudes):
     - **Stable orbits:** control 0, 0, 0 of 8; σ floor 0, 0, 1 of 8. On target: 0 of 48.
     - **Seed 2, both arms:** never burns (Δv spent 0); 6 crash and 2 decay. Their
       `per_episode` is identical, because a policy that never thrusts flies the same
       trajectory whatever σ trained it.
     - **ctrl-s3:** "engine stays on". 6 of 8 burn the tank dry at full throttle, 5 of them
       escaping. Its training escape share over epochs 100–399 is 0.21; every other run's is
       ≤ 0.01.
     - **sig06-s1:** 5 crash with throttle ≤ 19 % of the second half. 3 burn the whole second
       half and sit at periapsis 52–56 km.
     - **ctrl-s1 ends on low, eccentric orbits; sig06-s3 circularises just under the
       atmosphere.**
       - ctrl-s1 (periapsis 19–65 km, e ≤ 0.074, 0 of 8 stable) splits three ways:
         424242–424245 end at e 0.055–0.074, apoapsis 92–125 km and periapsis 19–26 km;
         424246–424247 spend about 500 m/s, then sit engine-off on 49/27 km orbits;
         424248–424249 spend nothing and are bit-identical to seed 2's episodes (their starts
         are at 0.993 and 1.019 v_circ).
       - sig06-s3: e ≤ 0.02, apoapsis 77–96 km, periapsis 51–69 km, and 1 of 8 stable (at
         86.5/75.9 km).
       - They score 0.96 and 1.01 reward per step in evaluation.
       - Neither fails (link 1) in training; sig06-s3 ends at 0.99.
   - **Training:**
     - The curriculum reaches 0.998 at epochs 50, 49 and 75 in the control, and 48, never
       (max 0.762) and 51 with the floor.
     - By link 1's definition the control fails in seeds 2 and 3, from epochs ~167 and ~73,
       and the floor in seed 2, from ~59. These are the first epochs of the window; by its last
       epoch they are 176, 82 and 68.
   - **Refuted:**
     - "fewer runs end 'engine never lights' with the floor": 2 against 1;
     - "the floor saturates later in each seed": seeds 1 and 3 saturate earlier.
   - **The definition is too loose.** sig06-s3 counts as "engine never lights" because it
     decays (as defined above) with the engine off, though it burned up to 568 m/s first. Counting only runs that
     never burn still gives 1 against 1. From now on, "engine never lights" also requires
     Δv spent < 50 m/s.
   - **What it means:**
     - On the frozen physics, the control flies 0/24 stable orbits, against link 8's 4/24 on
       the old vehicle and attitude. Three seeds cannot separate the two.
     - A σ floor does not move "engine never lights": seed 2 never burns in either arm. That
       agrees with 5a and 5c: saturation, and so σ, is neither necessary nor sufficient.
     - Of the three runs that do not fail (link 1: ctrl-s1, sig06-s1, sig06-s3), sig06-s3
       circularises just under the atmosphere and ctrl-s1 ends on low eccentric orbits, and the
       reward pays both almost in full. That is link 2 and L2 again, now on the frozen physics.
     - **Two of the eight evaluation starts pay most for doing nothing,** the sharpest form of
       L2. From 424248 (0.993 v_circ, ra/rp 69.8/52.5 km) a policy that never burns earns
       **1.0071** per step, more than sig06-s3's one stable orbit (1.0064). From 424249
       (1.019 v_circ, 118.4/64.6 km) it earns 0.979. Both periapses are inside the atmosphere,
       yet neither orbit comes down within 4000 steps: 424248's apoapsis sinks from 69.8 to
       65.7 km, and 424249's barely moves. In those two episodes the reward's best action is no
       action, and a smaller dead-zone (the next arm) makes no action easier.
   - **Decision** (agreed before the runs):
     - `sigma_lo` stays 0.03.
     - The next arm is a smaller throttle dead-zone, or none, against this control.
     - No arm reaches stable orbits reliably (1/48), so the reward step stays after #28
       point 3.

   (#28 comments 2026-12-11)
10. `predicted` → scored, **3 of 6 hold; no reward width reaches the target reliably, even from
    one fixed one-burn start.** The owner put this before link 9's dead-zone arm.
    - **Design:** one fixed start and a constant σ. Without them, the reward also drives the
      curriculum and σ (L1); with them, the reward's width is the only variable.
      - `configs/grazing.toml` at `4501a86` (#54): every episode starts horizontal at 75 km
        with the periapsis at the surface (0.970 v_circ).
      - The scripted controller circularises this start at 75.0/75.0 km for about 70 m/s.
      - σ 0.06; 400 epochs × 16 episodes, 1200 steps.
      - The one variable is `--reward-k-scale` 1, 10 or 100, which multiplies both reward k.
        The 1/e width in semi-major axis is then ~213, ~67 and ~21 km.
      - Seeds 1–3, the same in every arm. Local `runs/graz-k{1,10,100}-s{1,2,3}`.
    - **Fixed-start evaluation** (σ 0, 4000 steps, 1 episode, since a fixed start at σ 0 is
      deterministic; apsides as altitudes):
      - On target: k1 0/3, **k10 1/3** (77.7/71.9 km, 104 m/s), k100 0/3.
      - 7 of 9 runs end bound. Of those 7, 6 have a periapsis inside the atmosphere, at 38–69
        km, and 1 is on target. The other 2 crash after step 1200, past the training horizon.
      - The narrow arms' misses fall 0.8–3.8 km short of 70 km, a few m/s of burn. At k10 the
        reward scores k10-s1's decaying 75.6/69.2 km 0.994, against 0.996 for k10-s3's
        on-target orbit.
    - **Hardest-set evaluation** (8 episodes, as link 9): stable 1, 3 and 5 of 24 for k1, k10
      and k100; on target 2 of 72, both k10. Link 9's control was 0/24. k100-s1 is stable on 4
      of the 5 near-circular starts.
    - **Refuted:**
      - "k10 stable in ≥ 2/3": 1/3, with s1 missing by 0.8 km;
      - "k100 ends in escape in ≥ 2/3": 0/3. Two runs fly near-circular at 66–68 km periapsis,
        and one burns the tank dry;
      - "every run stable in ≤ 2/8 of the hardest set": k100-s1 has 4/8.
    - **What it means:**
      - **A narrow reward is found from this start.** k100 s1 and s2 end with the apoapsis
        within 3.3 km of target. This refutes L2's "a narrow one is not found", at least for a
        close start that needs one burn.
      - **Width buys precision at the apoapsis:** k1 misses it by 8.1 and 22.5 km, k10 and k100
        by 0.6–3.3 km.
      - **Width does not move the periapsis above the atmosphere.** The reward has no term for
        the atmosphere, so a decaying orbit and a stable one score almost the same (link 2,
        link 9).
      - The hardest-set trend (1, 3, 5 of 24) rests on 3 seeds per arm and is not separated
        from seed spread.
    - **Hypothesis** (owner, after the runs): a narrower reward makes the learned orbit more
      precise.
      - **Measure:** the apsides of the fixed-start episodes that end bound.
      - **Supported for the apoapsis:** k1 misses it by 8.1 and 22.5 km. k10 and k100 miss by
        0.6–3.3 km in all 5 of their runs that end bound without burning the tank dry.
      - **Not shown for being on target:** 0, 1 and 0 of 3.
      - **Hardest set:** stable 1, 3 and 5 of 24, which leans the same way but is within seed
        spread.
    - **Do the orbits inside the atmosphere crash?** Offline, each final orbit was flown again
      and coasted with the engine off (dt 1) until a crash or 10⁶ s.
      - **Every periapsis below 70 km crashes:** 38.0 km after 781 s, 47.3 and 46.4 km after
        2.5 and 6.8 orbits, and 66.2, 68.2 and 69.2 km after 98, 135 and 160 orbits.
      - **71.8 km (k10-s3) survives the full 10⁶ s.**
      - Density is exactly 0 from 70 km up, so "stable" is the right line. But just inside it,
        a crash comes days of simulated time later.
      - **Consequence:** with γ 0.99, about 100 steps ahead, no episode length can show the
        agent that crash; a check at the episode's end can.
    - **Decision** (agreed before the runs): no arm reaches the target in ≥ 2/3 seeds, so width
      is not the bottleneck.
      - **Owner, after the runs:**
        - k scale 10 is the base: it learned in 3 of 3 seeds and has the only on-target run.
          k100 never learned in one seed, needed 214 epochs in another, and all three of its
          final orbits decay.
        - The next variable is a check at the episode's end: a step-limit end on an orbit that
          is not stable counts as a crash. This comes before #40's offline check.
      - **The check's design:**
        - A constant penalty (the existing crash penalty), not one graded by periapsis depth
          and not a share of the reward so far; the reasons are in #55.
        - Run from this fixed start against k10, with seeds 1–3 (#55, predictions in the #28
          comment of 2026-12-12).

    (#28 comments 2026-12-11 and 2026-12-12)
11. `predicted` → scored, **0 of 5 hold; a check at the episode's end does not reach the burn
    it should shape.** Link 10's decision, run as one variable against k10.
    - **Design:** `--decay-is-crash` at `c171224` (#55). A step-limit end on an orbit that is
      not stable ends as `decaying`: the crash penalty (−5) and no bootstrap.
      - With the flag off it trains bit-identically to `4501a86`, so link 10's k10 runs are
        the control.
      - `configs/grazing.toml --reward-k-scale 10`, seeds 1–3, 400 × 16 episodes, 1200 steps,
        dt 1 s. Local `runs/graz-k10dc-s{1,2,3}`. Scored like link 10, with the check on in
        evaluation.
    - **Fixed start:** stable 0/3, on target 0/3; the control had 1/3 and 1/3.
      - s1 crashes after 1517 m/s; s3 burns the tank dry and crashes.
      - s2 ends at 82.4/64.8 km for 106 m/s, so it decays.
    - **Hardest set:** stable 2/24, on target 0/24; the control had 3/24 and 2/24. s2's two
      stable episodes are bound orbits with a ~2,600 km apoapsis that leave the domain.
    - **Training, epochs 300–399:**
      - `decaying` share: 0.42, 0.25 and 0.90.
      - Reward per step: 0.82, 0.79 and 0.55; the control had 0.93, 0.92 and 0.84.
      - Median value loss: 3.9, 0.23 and 8.4; the control had 0.04–0.06.
      - Each seed swings for about a hundred epochs at a time between mostly stable endings and
        nearly all `decaying`.
    - **Refuted:**
      - stable ≥ 2/3: 0/3;
      - on target ≥ 2/3: 0/3;
      - `decaying` share ≤ 0.2 in ≥ 2/3 seeds: 0.42, 0.25, 0.90;
      - hardest set stable ≥ 3/24: 2/24.

      "Stable runs spend 60–150 m/s" cannot be scored, because no run is stable.
    - **What went wrong in the design:** the plan argued that with γ 0.99 the agent sees
      about 100 steps ahead, so a crash days away is invisible. The episode's end is just as
      far.
      - **The burn comes early:** from this start the ship falls below 70 km 149 s in (Kepler,
        engine off), so the burn that sets the periapsis comes within the first ~150 steps.
      - **The check comes at step 1200.** Discounted over the ~1050 steps between, the −5
        and the lost bootstrap (~100) are worth γ^1050 ≈ 2.6 × 10⁻⁵ of their size at the burn.
      - **Only the last ~100 steps feel it,** and the observation has no time-to-go. The
        critic cannot tell step 1150 from step 300 on the same orbit, which fits the value
        loss.
      - **The failed policies act late:** dc-s1 and dc-s3 keep the throttle open for 48 % and
        96 % of the evaluation's second half; the control runs, 0 %. That fits, but it is an
        interpretation.
    - **Decision:**
      - **The rule agreed before the runs** (stable ≤ 1/3) named a penalty graded by
        periapsis depth next.
      - **Not run as specified:** at the episode's end, a graded penalty has the same reach
        problem.
      - **Proposed instead:** the same idea on every step. The orbital reward counts zero
        while the periapsis is below 70 km, a constant gate first, graded by depth if needed.
        Same start, k10, seeds 1–3. At k10 a 69.2 km periapsis would then score 0 a step and
        71.9 km 0.996, instead of 0.994 and 0.996.
      - **The graded version exists:** #27's linear taper (link 3), from 1 at 70 km down to
        0.5 at the surface. It was tested only on the full start distribution, where L1
        confounds it. At 69.2 km it takes only 0.6 % off the reward, so the gate comes first.
      - **The owner decides** which arm comes next. `decay_is_crash` stays off by default and
        does not join the base.

    (#28 comment 2026-12-12, scoring)
12. `predicted` → scored, **4 of 5 hold; neither a gate nor #27's taper beats the control from
    the grazing start.** The owner's choice after link 11: the gate, cross-checked against the
    taper, to see whether the taper is worth building in.
    - **Design:** `--atmosphere-reward gate|taper` at `269420a` (#58), each one variable against
      link 10's k10 runs.
      - With the option at `none`, training is bit-identical to main.
      - **gate:** the orbital reward is 0 while the periapsis is below 70 km.
      - **taper:** #27's linear taper, ×1 at 70 km to ×0.5 at the surface.
      - Same config, seeds, scoring and evaluation as link 11. Local
        `runs/graz-k10{gate,taper}-s{1,2,3}`.
    - **Fixed start:**
      - gate: stable 1/3, on target 0/3. gate-s2 reaches 89.4/85.5 km for 697 m/s.
      - taper: stable 1/3, on target 0/3. taper-s2 reaches 80.1/75.4 km for 223 m/s, with the
        apoapsis 0.14 km outside the band.
      - The control had 1/3 and 1/3.
    - **Hardest set:**
      - gate: stable 4/24, on target 0/24.
      - taper: stable 1/24, on target 0/24.
      - The control had 3/24 and 2/24.
    - **The gate's flat region:** gate-s1 and gate-s3 never earned more than the alive bonus
      (0.005 a step), and gate-s2 found the gate only at epoch 380 of 400. They end differently:
      - gate-s1 drifted into link 6's "engine stays on" escape (every episode of epochs
        300–399);
      - gate-s3 ended 92 % of epochs 300–399 at the step limit on the alive bonus, with its
        periapsis below 70 km. It escapes only in the σ 0 evaluation.
    - **Taper:** it learns in 3/3 seeds, with the first epoch at ≥ 8/16 step-limit endings at
      22, 31 and 24. Its periapses are no better than the control's: 75.4 km, 46.1 km, and one
      escape. taper-s1 reached curriculum 0.97 by epoch 100, then collapsed into escape:
      72 % of its episodes in epochs 300–399 escape (C1's Open item, the escape penalty).
    - **Scored:** held:
      - gate found in ≤ 2/3 seeds (1/3);
      - every seed that found it is stable;
      - taper learns in 3/3;
      - taper stable ≤ 1/3.

      Refuted: "every stable fixed-start run is on target, for 60–150 m/s".
    - **Decision** (rule agreed before the runs):
      - **The taper is not built in.** It is 1/3 against 1/3; the rule needed ≥ 2 more stable
        seeds. It stays an option.
      - **The gate on its own is not found.** The rule's next C1 arm is the gate with a
        scaled-down taper below it.
      - **The owner moved the next work to a layered agent** (#59, chain C5). That arm stays
        open here.

    (#28 comment 2026-12-12, gate and taper)

**Lessons**
- **L1.** The curriculum and σ are driven by the reward, so a reward change also changes the
  curriculum's speed and the exploration. A reward comparison is then not one variable (link 3
  was confounded).
- **L2.** A reward wide enough to be found everywhere does not separate success from failure; a
  narrow one is not found. *Refined by link 10:* from a close one-burn start, a reward 10× narrower
  in k is found and gives the apoapsis within a few km. What no width separates is a periapsis just
  inside the atmosphere from one just above it.
- **L11.** A reward or penalty reaches only the decisions within about 1/(1 − γ) steps of it
  (~100 at γ 0.99). Put it where the decision is made, not where the consequence shows: an
  episode-end check did not reach a burn 1050 steps earlier (link 11).

**Open:**
- **the physics freeze** (ROADMAP, Stage 0) is declared at `05e1f1a`, where link 9's control
  arm ran. Parts beyond the spreadsheet's empty mass (probe core, reaction wheels) are outside
  it (#44): adding any later is a physics change;
- **paused for chain C5** (the owner, 2026-12-12): the gate with a scaled-down taper below it,
  i.e. a slope plus a step at 70 km, from the grazing start (link 12's rule);
- **then the wide-plus-narrow reward** from the same start (#28 point 4). After that, a σ scan
  (0.03, 0.06, 0.12), then back to the full start distribution;
- #40's offline check (a Δv-to-apsis reward), if the check and the wide-plus-narrow reward do
  not reach the target;
- a smaller throttle dead-zone, or none, against link 9's control (link 9's decision; the owner
  put link 10 first);
- the curriculum capped at 0.9, link 5's other check, is untested;
- an escape penalty (link 6's next variable) for "engine stays on", which is back in ctrl-s3
  (link 9);
- then #28's points 1–3 as one-variable runs on ≥ 3 seeds named before training. Two of them
  are still `hypothesis`: "drive the curriculum by a fixed skill measure" (from L1) and "a sum
  of a wide and a narrow term" (from L2);
- then repeat link 3;
- Verlet s1's escape at partial throttle (link 6), which neither 5b nor 6 explains.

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
   - 2699–2702 m/s left, on the vehicle that dropped 30 t of empty tanks. As one stack (#44):
     1624 and 1622 m/s at dt 0.5 and 1 (standard gravity, #48), still 2 burns, 75.06/74.94 and
     75.04/74.95 km. With its three nose cones (#44, part 2): 1602 and 1603 m/s, 2 burns,
     75.05/74.95 and 75.05/74.96 km.

   (#22, #25; #33 review; #44)
4. `observed` → fixed: from above target, the velocity law costs 1.9–13× the Hohmann Δv
   (150 km down to 80 km). From an 85 km circular orbit it drives the periapsis to 62.8 km,
   into the air. The trims now take over once the orbit is bound and the periapsis clears the
   atmosphere. Circular starts at 80/85/100/120/150 km, dt 1:
   - before: 16–104 burns, 111/120/143/181/225 m/s, periapsis down to 61.9–62.8 km;
   - after: 2–4 burns, 8.4/16.9/41.7/73.5/118.7 m/s against Hohmann 8.4/16.8/41.2/72.6/117.3,
     periapsis never below 74.1 km.

   Starts at a periapsis above circular speed now wait one orbit for a cheaper burn. At 1.10
   v_circ: 229 m/s, on target at 2648 s, against 250 m/s at 71 s. (#21 review, #26 re-review,
   #38)
5. `observed`: the overhead costs propellant, not orbits. On `evaluate`'s hardest starts (dt 1,
   4000 steps, σ 0, `main` at `8dd7d04`), the scripted controller ends with both apsides within
   ±5 km of 75 km:
   - 8/8 on `evaluate`'s seeds 424242–424249, using 73–461 m/s (73–253 m/s as first reported;
     see link 6);
   - 64/64 on seeds 1000–1063, using 114–537 m/s (114–358 m/s as first reported). With #38,
     31–537 m/s and 64/64: 19 episodes changed, all cheaper, 318 m/s saved of 19 184.
   - As one stack (#44), on top of #38: 8/8 using 73–449 m/s and 64/64 using 31–538 m/s. The
     49 episodes that never staged are bit-identical; the 23 that did changed by −2.6 % to
     +0.3 %.
   - With the nose cones (#44, part 2, 0.6 t): the same ranges, 8/8 and 64/64. Every episode
     changed, by −3.7 % to +1.4 %.

   This is the scripted bar for Gate 0a (`ROADMAP.md`). Measured by the laptop session and
   reproduced by the cloud session. (#33 review) A test now pins it on `evaluate`'s first three
   seeds with `is_on_target`, the criterion `evaluate` reports as `on_target` (#36).

6. `observed`: the first reported Δv were `initial dV − dv_remaining_mps`. That undercounts any
   episode that stages: dropping empty tankage lowers the dry mass, so `dv_remaining_mps` goes
   up. 23 of the 72 evaluation episodes stage. On seed 424242 the difference says 252.9 m/s;
   thrust over mass, integrated, says 461.2 m/s. Specific orbital energy rises by
   0.847 MJ/kg, which needs at least ~370 m/s. The scripted mission spends ~3447 m/s, not
   2423. The numbers above are integrated thrust. Since #44 nothing is dropped, so this
   undercount no longer arises; Δv is still reported as integrated thrust. (#38, #44)

   **In the code since #42:** `Rocket.dv_spent_mps` sums the thrust acceleration both
   half-kicks apply, and `evaluate` reports it per episode (`dv_spent_mps`) with
   min/median/max. Predicted on #42, at #41's commit (`8381f3e`, still staged): 73.3–461.2 and
   31.2–536.8 m/s within 1 m/s of the out-of-tree measurement. Result: 73.3–461.0 and
   31.2–536.7, at most 0.14 m/s apart. **Hit.** On the one-stack vehicle (`8ae5ffb`):
   73.3–449.3 m/s (median 150.0) on seeds 424242–424249, 31.2–538.4 (median 303.5) on
   1000–1063, and the mission 3442.6 / 3445.1 m/s at dt 0.5 / 1. (#42)

   **Δv left used Kerbin's gravity (fixed in #48).** `dv_remaining_mps` took Isp × 9.8103
   (Kerbin's surface gravity). Isp is defined with standard gravity, 9.80665, and the Twin
   Boar's thrust over mass flow implies 9.8065. So every Δv left before #48 read 0.0375 % high:
   5122 → 5120 m/s at full load, about 1 m/s on the staged mission's 2699–2702, which are kept
   as measured. With the fix, Δv spent equals the drop in Δv left to within 0.01 m/s on all
   72 scripted evaluation episodes, as #42 first asked. The mission now ends with 1624.4 /
   1621.8 m/s left at dt 0.5 / 1, instead of 1625.0 / 1622.4. Δv spent and the orbits are
   unchanged. (#48)
7. `observed`: after #38, 97 % of the scripted Δv on the 72 evaluation episodes is spent before
   the hand-over, by the velocity law lifting a periapsis that starts in the air (71 of 72
   starts). An impulsive, drag-free two-burn estimate puts the scripted cost at a median 1.23×
   and at most 11× (seed 1005, 62.5 km). It is a reference, not a bound: it ignores drag. (#38)
8. `observed` → fixed: the integrated attitude was measured from local vertical, so a vehicle
   commanding zero turn rate turned with the local vertical for free, at the orbital rate
   (0.19 °/s at 75 km). The attitude is now inertial, and the angle from vertical is derived
   from it. Effect on the scripted controllers, which command a rate every step, at `8ae5ffb`
   with and without the change (dt 1, `HARDEST` starts, σ 0, integrated thrust):
   - **Mission, seed 0, dt 0.1–2:** still 2 burns in orbit, ra/rp 75.01–75.06 / 74.94–75.00 km,
     Δv within 0.8 m/s of before.
   - **Evaluation seeds 424242–424249:** 8/8 on target, 73.8–448.3 m/s (was 73.3–449.3).
   - **Seeds 1000–1063:** 64/64 on target, 31.2–538.6 m/s (was 31.2–538.4).
   - **Per episode:** 68 of 72 change; 26 are cheaper and 42 dearer. All are within −9.6 to
     +6.1 m/s, except seed 424244, which is 45.9 m/s cheaper (137.6 → 91.7) because its burns
     fall at different times.

   Those figures are at `8ae5ffb`, before the nose cones (#49) and g0 (#48). Re-measured on
   `main` at `08bee2c` with and without the change, with the same settings and Δv as
   `dv_spent_mps` (#50 review):
   - **Mission, seed 0, dt 0.1 / 0.5 / 1 / 2:** still 2 burns in orbit. Δv was 3444.2 / 3444.9 /
     3444.2 / 3444.6 m/s and is now 3444.5 / 3444.7 / 3446.2 / 3444.8, at most 2.0 m/s apart. Δv
     left is 1600.5–1602.1 m/s, and ra/rp 75.02–75.06 / 74.93–75.00 km.
   - **Seeds 424242–424249:** 8/8 on target, 73.7–448.2 m/s, total 1789 (was 73.3–448.8, total
     1827).
   - **Seeds 1000–1063:** 64/64 on target, 31.2–538.6 m/s, total 18 877 (was 31.1–537.9, total
     18 869).
   - **Per episode:** all 72 change; 28 are cheaper and 44 dearer. All are within −9.6 to
     +6.0 m/s, except 424244 again: 132.5 → 91.6 m/s.

   Training sees the change. A policy that holds an attitude now has to turn at the orbital
   rate, and the observed pitch rate is inertial. So this is a physics change, and it belongs
   before the physics freeze (ROADMAP, Stage 0). Runs before and after it are not comparable,
   so C1's control arm waits for it. (#8)

**Lessons**
- **L3.** Every controller fix was found by sweeping dt and the starting states, not by the
  default case the tests flew. Review sweeps belong in the tests.
- **L9.** A quantity derived from bookkeeping (`dv_remaining_mps`) is checked against one
  derived from the physics (integrated thrust, orbital energy) before it becomes a bar. (Link 6)

**Open:**
- the velocity law's phase in the air (link 7). It is now where the scripted bar's overhead
  is, and #29's Δv comparison inherits it.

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
5. `observed` → fixed: the simulated vehicle was not the craft. The v20 notebook, which
   `ksp_sim` was ported from, dropped the six Jumbo-64s and three X200-32s once empty. The
   craft is one stack with no decouplers (owner, #44); v18 dropped nothing either. That gave
   the model 6198 m/s against the craft's 5120 (vacuum Isp, full load; 6200 and 5122 before
   #48 fixed g0). As one stack, the
   scripted mission (seed 0, dt 0.5 and 1, 2500 s) costs the same, 3443–3446 m/s against
   3446–3447, and ends with 1622–1624 m/s left instead of 2699–2702. So the ~3450 m/s that
   link 3 compares stands; the Δv left was 1080 m/s too high. That Δv left is the craft's
   return and assisted landing after it releases its 10 t payload (owner, #44). Predicted on
   #44 before the change: mission Δv 3460–3550 m/s (missed: unchanged), Δv left 1550–1700
   (hit).

   Part 2 added the three nose cones the model lacked: Protective Rocket Nose Cone Mk7,
   2.5 m, 0.2 t each, mass only (drag still reads the engine circles). Pad 408.1 t, dry
   72.1 t, one-stack Δv 5100 m/s (standard gravity, #48). The mission spends 3445 m/s at dt 0.5 and 1 and ends with
   1602–1603 m/s left. Predicted on #44: 3443–3456 m/s (hit), 1590–1605 m/s left (hit); 8/8
   and 64/64 (hit); every evaluation episode changes (hit), each within ±2 % (missed: seed
   424244, −3.7 %, 137.6 → 132.5 m/s). Parts beyond the spreadsheet's empty mass (probe
   core, reaction wheels) are not known and not modelled. (#44)

**Lessons**
- **L4.** "Can RL find something cheaper?" needs a bar from the same simulator: the best
  scripted solution. It also needs a reward in which the saving is worth something.
- **L10.** A model ported from an earlier version is checked against the owner's description
  of the real craft, part by part, before it becomes a bar. A drawing made the staging
  visibly impossible at a glance. (#44, link 5)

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

## C5. Can a layered agent fly the manoeuvre that one per-second policy did not? (#59)
The layers (#59, the owner's design; ROADMAP *Layers the end state needs*):
- the **captain** is Guidance at the manoeuvre level: which orbit to reach, with a Δv budget, in
  a few decisions;
- the **helmsman** is the Guidance → Control hand-over: which burns, where, how much, which
  way, in about 10× the captain's decisions;
- the **pilot** is Control: throttle and attitude each step, as C1's policy does.

The approach is successive approximations. Each layer is first replaced by an exact or scripted
stand-in, then learned on its own while the layers below it stay fixed.

1. `observed`: **the exact executor and a scripted helmsman meet Gate 0a's scripted bar.**
   - **The setup** (`8be9524`, `ksp_sim/helmsman.py`):
     - There is no pilot yet. An ordered burn is flown exactly: the vehicle points at once
       with no rotation, holds that inertial attitude, and burns at full throttle until the
       ordered Δv is delivered.
     - Coasts and burns use the simulator's integrator, drag included.
     - An episode is at most 5 decisions, and the orbit is judged at 4000 s.
   - **The scripted helmsman:** apsis to apsis by vis-viva. Each burn is along the velocity at
     an apsis and puts the other apsis at 75 km. A finite burn misses by a few km (400 m/s
     lasts ~26 s), so it takes 1–3 burns.
     - Grazing start: on target, 1 burn, 68.3 m/s.
     - Gate 0a's evaluation seeds 424242–424249: **8/8 on target**, 23.9–410.6 m/s, median
       74.2, total 1296.
     - Seeds 1000–1063: 64/64 on target, 5.7–464.4 m/s.
   - **The scripted pilot's bar,** for comparison (C2 link 8): 8/8 at 73.7–448.2 m/s and 64/64
     at 31.2–538.6 m/s.
   - **The first version failed seed 424242.** It assumed the vehicle was still at an apsis
     after a long burn and ordered tiny burns from the wrong point. Going apsis to apsis fixed
     that. (#59)
2. `predicted` → scored, **2 of 6 hold; the learned helmsman flies stable orbits, but too
   high, because the k10 reward barely separates the band from a 20 km miss.** A learned
   helmsman over the exact executor, trained on Gate 0a's start distribution from epoch 0 with
   no curriculum.
   - **Setup:** PPO, 300 × 64 episodes, σ 0.05, seeds 1–3, `8be9524`, local `runs/helm-s1..3`.
   - **Reward,** terminal only:
     - −1 for a crash;
     - otherwise the k10 orbital reward, halved unless the orbit is stable, minus 0.2 per
       1000 m/s.
   - **Predictions:**
     - stable on ≥ 6/8 of the hardest set in every seed;
     - Gate 0a not met by all three seeds;
     - grazing start stable in 3/3 and on target in ≥ 2/3;
     - median Δv ≤ 111 m/s;
     - 2–4 decisions on average;
     - training return above +0.5 before epoch 100.
   - **Rule:**
     - met: the owner decides on the tag, and the next approximation is a pilot that turns;
     - stable but not on target: σ annealed from 0.05 to 0.01;
     - not stable: read the episodes first.
   - **Hardest set** (Gate 0a's evaluation, seeds 424242–424249, σ 0):
     - stable 7/8, 3/8, 7/8; on target 1/8, 0/8, 0/8;
     - median Δv 179.0, 104.8 and 212.8 m/s, against the scripted 74.2;
     - mean decisions 2.9, 2.3 and 3.3.
   - **Grazing start:** stable 3/3, on target 1/3 (s1: 78.68/74.14 km, 170.4 m/s, 2 burns).
     s2 and s3 end at 93.6/70.5 and 96.6/74.5 km.
   - **Training:**
     - the mean return turns positive by epoch 150 in s3 and by epoch 200 in s1 and s2;
     - it ends at +0.18, +0.07 and +0.18, and the best single episode reaches +0.88 to +1.00
       from epoch 150 on;
     - crashes fall from 15–26 of 64 at epoch 0 to 7–13;
     - decaying endings rise from 0 to 13–26 of 64, with σ 0.05.
   - **Scored:** held:
     - Gate 0a not met;
     - 2–4 decisions.

     Refuted:
     - stable ≥ 6/8 in every seed (s2 3/8);
     - on target ≥ 2/3 from the grazing start (1/3);
     - median Δv ≤ 111 m/s (s1 and s3; s2's median episode is not stable);
     - return above +0.5 before epoch 100 (it was still −0.23 to −0.26 there).
   - **Reading the episodes** (the rule's "not stable" branch, for s2):
     - **s1 and s3 get the periapsis right and the apoapsis too high.** s3's periapses are
       74.0–77.4 km in 7 of 8, with apoapses at 91–101 km. A third burn at periapsis would
       lower the apoapsis, and the policy does not order it.
     - **The reward does not ask for it.** k10 pays 0.93 at 95.5/74.0 km against 1.00 on
       target. That 0.07 is about 350 m/s of the Δv term, and σ 0.05 explores about
       ±50 m/s. What k10 does separate is stable from decaying, by the factor 2, and that
       is what all three seeds learned.
     - **s2 stops after one burn, or none,** in 5 of 8 (2.3 decisions). Its 5 decaying
       orbits have periapses at 57–68 km. From 1.019 v_circ it orders "done" at once. A decaying orbit near the target
       pays about 0.47, a crash −1: a local optimum short of the second burn.
     - This is L2 again, now without C1's reach problem (L11): the width of the reward
       decides the precision, and k10 is wider than the ±5 km band.
   - **Decision:** for the owner. The rule's σ anneal is for "stable but not on target";
     the reading says the reward, not the noise, sets the precision. See Open.

   (#59 comment 2026-12-12, prediction; #59 comment 2026-12-12, scoring)

**Open:**
- **the helmsman's precision** (link 2), one variable against link 2's runs, for the owner to
  choose:
  - a reward that separates the band: wide plus narrow, e.g. k10 + k300 (C1's #28 point 4,
    still `hypothesis` there). k300 pays 0.88 at 80/75 km and 0.14 at 95/75 km, where k10
    pays 1.00 and 0.94;
  - or the rule's σ anneal, 0.05 to 0.01, on the k10 reward;
- **L2 holds in C1 and C5:** by CLAUDE.md, a lesson across two chains becomes a rule there.
  Proposed: "before training, tabulate the reward at the gate's edges: it must separate a
  pass from a near miss by more than the noise in the return";
- the captain: scripted first (the order is fixed at 75/75 km today), then learned where the
  answer is not analytic;
- a pilot that turns, executing the same orders, scripted first;
- where the pilot's gate goes: before Gate 0b, or as part of it (the owner's call). Gate 0a
  needs only the helmsman over the exact executor (the owner, 2026-12-12);
- the helmsman's next approximation (the owner, 2026-12-12):
  - rotations become decisions, executed at a finite turn rate;
  - the throttle is a choice, not full or nothing.

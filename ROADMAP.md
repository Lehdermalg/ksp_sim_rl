# Roadmap: from one rocket in 2-D to any rocket in KSP

**Long-term goal:** an agent, or a panel of agents, that flies **any custom-built rocket in
Kerbal Space Program**, connected to the game through a mod such as kRPC. It reads the vehicle,
works out what it can do, plans a mission, and flies it with no hand-tuning for that design.

This file is the plan, and it is meant to change. `FINDINGS.md` records what we learned; this
file records where we are going and what we would need to see before taking the next step.

## How to use it
- **Each stage is useful on its own**, so stopping after any stage still leaves something that
  works.
- **Each stage has a gate**: a measurable result that says it is done, and that is reported
  with scope, commit, config and seeds (CLAUDE.md, Results). Work on a stage may start before
  the previous gate is met, where it does not depend on it.
- **Change this file by PR**, like code. When a finding changes the plan, the PR links the
  `FINDINGS.md` chain that caused it. Dropped or reordered stages stay listed under *Changes*
  with the reason.
- **Labels and branch names follow the stages:** `stage-N`, `bN` for Track B skills, `k0`/`k1`,
  `d0`/`d1`/`d2`, `process`. The issue list filters against this file, and a branch name says
  where its work belongs (CLAUDE.md, Branches and merging).
- **A met gate is a git tag** (`gate-0a`, …) on the commit it was measured on, so every gate
  can be reproduced.

## Layers the end state needs
The stages build these layers in order of dependence.

| Layer | Decides | Rate | Built from | In #59's terms |
|---|---|---|---|---|
| Mission | what to do: abort or continue, staging, which transfer | seconds to minutes | an agent or a voting panel with kRPC as its tool | the captain, across a mission |
| Guidance | the trajectory to fly | about 1 Hz | trajectory optimisation, with learned parts where they help | the captain, per manoeuvre: target orbit and Δv budget; then the helmsman: the burns |
| Control | attitude and throttle now | physics rate, ~50 Hz in KSP | feedback control, possibly learned | the pilot |

Both sets of names stay (the owner, 2026-12-12). FINDINGS chain C5 follows the layered agent.

**A panel belongs in the mission layer.** Independent judges with a vote, or a rule that they
must agree, make slow, discrete decisions robust. Their disagreement is an uncertainty signal
that hands over to a conservative fallback. Averaging continuous controller outputs does not
work: two good manoeuvres can average to a bad one.

---

## Stage 0: one fixed rocket in the 2-D simulator *(current)*
The vehicle as `ksp_sim` defines it: payload to low Kerbin orbit.
- **The physics freeze:** C1's control arm and Gate 0a's runs train on physics that then stays
  fixed, so that each comparison after it changes one variable.
  - **In it:** velocity Verlet (#17, #20); the vehicle as one stack (#46) with its three nose
    cones (#49); the inertial attitude (#8, #50). `dv_spent_mps` and g0 (#42, #48) are
    bookkeeping, and no training input reads them.
  - **Outside it:** parts beyond the spreadsheet's 71 500 kg empty mass, such as a probe core
    or reaction wheels (#44). Only the craft file can settle them, and adding any later is a
    physics change.
  - **Declared at `05e1f1a`** (see *Changes*), where C1 link 9's control arm trained. The
    physics files are identical on `f2abb11`, so runs there count as on the frozen physics.
    After it, a physics change needs a new control arm and the scripted bar re-measured.
    (Chains C1 and C2)
- **Gate 0a, circularisation:** a learned policy flies stable orbits with both apsides within
  ±5 km of 75 km, from the hardest starts.
  - **A layered system counts** (the owner, 2026-12-12; #59). A learned helmsman over the exact
    executor (orders flown without turning) is enough on its own. The result states which
    layers were learned and what executed the burns. A pilot that turns is Gate 0p.
  - **The bar:** ≥ 6/8 evaluation episodes on **each of 3 seeds named before training**, all
    of them, so a best-of-many selection can't meet it. (#28, #31, #27, #16; chain C1)
  - **The evaluation is fixed too:** `evaluate`'s defaults, i.e. the hardest start
    distribution, dt 1, 4000 steps, σ 0, and evaluation seeds 424242–424249. Report the Δv
    used next to the count: `evaluate`'s `dv_spent_mps`, the thrust acceleration actually
    applied (#42).
  - **Measured by `evaluate`'s `on_target` (#36):** a stable orbit with both apsides within
    `--band-km` (default 5) of 75 km, counted as `on_target_orbits`. `stable_orbit` only checks
    that the periapsis is above the atmosphere, and is kept so earlier results stay comparable.
  - **The scripted bar:** on exactly that evaluation (`main` at `8dd7d04`), the scripted
    controller meets the gate: 8/8 within ±5 km, using 73–461 m/s. On seeds 1000–1063 it
    flies 64/64, using 114–537 m/s; with #38, 31–537 m/s. As one stack (#44): 73–449 and
    31–538 m/s, unchanged with the nose cones. With the inertial attitude (#50): 73.7–448.2
    and 31.2–538.6 m/s. Δv is integrated thrust, as `evaluate` reports it
    (`dv_spent_mps`, #42): the first report undercounted staging (C2, link 6).
    So the gate can be flown in this simulator, as CLAUDE.md's Verification rule asks. (Chain
    C2, links 5–7)
  - **Met: tagged `gate-0a` at `e85b7d4`** (the owner, 2026-12-16; C5 link 10, 2026-12-14).
    - **The bar:** seeds 1–3 have 7, 6 and 7 of 8 on target, under `kepler` and with the same
      weights flown on Verlet, the gate's own evaluation. All 8 seeds have ≥ 6/8 (7, 6, 7, 6,
      7, 7, 6, 6): 52/64 on target, 62/64 stable.
    - **The layers:** a learned helmsman (PPO, the Δv-to-target reward, the squared Δv scale, 10
      decisions, σ annealed from 0.05 to 0.01, trained on the exact `kepler` coast) over the
      exact executor, which flies its orders without turning. No pilot: that is Gate 0p.
    - **The Δv** (`dv_spent_mps`), min / median / max per episode: seed 1 5.8 / 141.1 / 508.3,
      seed 2 13.9 / 116.9 / 512.8 and seed 3 17.9 / 133.3 / 564.8 m/s. The scripted helmsman
      over the same executor uses 23.9–410.6, median 74.2 (C5 link 1).
- **Gate 0p, the pilot:** a pilot that turns flies Gate 0a's orders (the owner, 2026-12-12;
  #59).
  - **What changes from Gate 0a:** the exact executor is replaced by a pilot. It turns at the
    vehicle's rate and sets the throttle, where the exact executor points instantly and burns
    at full throttle. Everything else stays: the scripted helmsman that gives the orders, and
    Gate 0a's evaluation.
  - **One learned layer:** the orders come from the scripted helmsman, so the pilot is the only
    learned layer. The gate is evaluated on those orders; orders from learned helmsmen are
    training data only (Training set, below).
  - **The bar:** ≥ 6/8 on target on each of 3 seeds named before training, with Δv no more
    than 17 % above the exact executor's in every episode on target on both sides; the others
    are reported apart. A scripted pilot flies it first and sets X.
  - **Set: X = 17 %** (C5 link 20, #120; the owner, 2026-12-17). The scripted pilot that turns
    flies Gate 0a's orders 8/8 on target. Its largest excess, 424242's +16.31 %, rounded up,
    sets X, on n = 1 (the next is +10.99 %). It uses the owner's choices of 2026-12-17: the
    simulator's rates, turn first with ignition within 1°, the radially-up start, the inertial
    attitude held during a burn, and full throttle with the last step trimmed.
  - **How Δv is compared:** total Δv spent per episode (`dv_spent_mps`, the thrust
    acceleration integrated over every step), from the same start states (Gate 0a's evaluation
    seeds). A burn in the wrong direction counts in full, which is how a pilot's losses show.
    On one side, scripted helmsman + pilot; on the other, scripted helmsman + exact executor.
    The helmsman reacts to where each burn actually left the vehicle, so after the first burn
    the two sides' orders differ, and "the same orders" cannot be compared. The PR that sets X
    says whether X bounds the median or every episode, and which episodes it covers: those on
    target on both sides, or all 8 with the misses reported apart. *Answered* (#120, the owner,
    2026-12-17): every episode, those on target on both sides, the others reported apart.
  - **The exact executor's reference** (C5 link 1, `8be9524`; reproduced at `991778b`): 8/8 on
    target, 23.9–410.6 m/s per episode, median 74.2, total 1296.
  - **Decisions are reported too:** per episode, next to the exact executor's. On these starts
    it takes 2–3 decisions: 1–2 burns, then the order that ends the episode (counted at
    `991778b`). The helmsman can correct a sloppy pilot with extra burns, up to the decision
    cap (`decisions_max`). The on-target count would hide that; the extra Δv and the extra
    decisions show it.
  - **Training set:** orders sampled from the scripted and learned helmsmen across start
    states, with perturbations, so the pilot learns "deliver this Δv in this direction" and
    not one task.
  - **Why before Gate 0b:** in orbit the burns are short and drag-free, and the exact executor
    gives an exact reference. An ascent is continuous steering in the atmosphere, the pilot's
    hardest job. Testing the pilot for the first time there would add two new things in one
    gate. (Chain C5)
- **Gate 0b, launch:** a learned policy flies from the pad to the Gate 0a orbit.
  - **After Gate 0p:** the launch is ordered by the upper layers and flown by the pilot (#59).
  - **The bar:** ≥ 6/8 episodes on each of 3 pre-named seeds, with Δv no more than X % above
    the best scripted ascent (#29).
  - X is set once #29 has its number. Beating the baseline is #30's research question, not
    this gate. (#7, #29, #30; chain C3)
- **Already met:** the scripted baseline flies both tasks: circularisation as above, and the
  mission from the pad. On `main` at `8dd7d04`, seed 0, the mission flies dt 0.1, 0.2, 0.5, 1.0 and 2.0 with 2 burns in orbit each. It ends at ra/rp
  75.04–75.06 / 74.94–74.97 km, with 2699–2702 m/s left. That vehicle dropped 30 t of empty
  tanks the craft keeps; as one stack it ends with 1622–1624 m/s left at dt 1 and 0.5 (#44,
  #48), and with its three nose cones 1602–1603 m/s (#44). With the inertial attitude: 1600.5–1602.1
  m/s at dt 0.1–2, still 2 burns (#50).
  (#20, #21, #25; chain C2)

## Track B: a family of skills in 2-D, a cheap testbed for the mission layer
The mission layer (Stage 4) composes skills. A decision tree, a voting panel, or a captain
agent handing tasks to sub-agents can all be built and compared in 2-D, where an episode costs
seconds, before any of them meets KSP. This track runs alongside Stages 1–3.

**Each skill is a separate agent with a contract:**
- a **start set**, the states it accepts;
- a **success set**, where it hands over;
- its own baseline, scripted first, as for Stage 0.

The contracts are tested directly: one skill's success set must lie inside the next skill's
start set. That is the hand-over problem that makes one monolithic policy hard. Writing it
down per skill makes it testable.

| | Skill | Status | Needs in `ksp_sim` |
|---|---|---|---|
| B1 | Ascent: pad to a suborbital trajectory with apoapsis at target | one environment with B2 today (`going_to_orbit`) | split from B2, with the hand-over state as the contract |
| B2 | Circularisation | learning in progress (Stage 0) | — |
| B3 | Landing, with a sub-agent for the final suicide burn | missing | surface contact and touchdown criteria (vertical and horizontal speed, attitude); airless bodies first |
| B4 | Transfer between nearby bodies (Kerbin ↔ Mun) | missing | more than one body: patched conics with spheres of influence. The Mun's orbit is equatorial, so 2-D is close to exact. Minmus is inclined 6°, so it needs a plane change and waits for 3-D. |
| B5 | Rendezvous and docking | missing, along with all of RCS | a second vessel; RCS translation thrusters; relative-motion observations; docking criteria (closing speed, alignment) |
| B6 | Interplanetary transfer (Kerbin ↔ Duna, etc.) | missing | the Sun as central body, planets on their orbits, transfer windows. Duna's inclination is small, so 2-D holds for a first version. |

**Order:**
- B1/B2 first, then B3 on the Mun and B4: together they give the first composed mission.
- B5 needs the most new simulator, so it comes after.
- B6 reuses B4's machinery at a larger scale.

**Gate B:** a composed mission (pad → Kerbin orbit → Mun transfer → landing) is flown in 2-D
by separate skill agents under at least two mission-layer designs, for example a decision tree
and a captain with sub-agents.
- **Passing:** each design completes the composed mission in ≥ N/M episodes, on a set of
  missions and seeds named before the runs. N/M is set when B3 and B4 exist, like 0b's X.
- **Comparison:** the designs are compared on success rate, Δv, and how they handle an injected
  failure, with those measures named before the runs.
- Each skill also flies its own task from its whole start set.

## Stage 1: the bridge to KSP, and calibration
Connect to KSP1 through kRPC, which runs on the owner's machine, not in a cloud session.
- **First, measure the command loop.** Every kRPC command is a remote call from outside the
  game, so measure:
  - the round-trip latency;
  - the sustainable stream and command rates.

  The answer decides where the control layer lives: outside the game, as `ksp_sim` assumes, or
  inside it, with kRPC's AutoPilot or a small mod, while the agent sends set-points. This comes
  before the interface is fixed.
- A `bridge` interface with one backend per game, kRPC for KSP1 first (see Side stage K). A
  backend:
  - reads the vessel (parts, stages, mass, thrust and Isp per stage, control authority);
  - streams its state at a fixed rate into the same table format `ksp_sim` records;
  - sends throttle and attitude commands.
- Fly the scripted mission controller in KSP on the reference vehicle, then compare the
  flight with `ksp_sim` on the same inputs: drag, thrust against altitude, attitude response,
  staging.
- **Gate 1:**
  - the scripted controller reaches a stable orbit in KSP;
  - every model difference that matters is measured, and the Δv used in KSP and in the
    simulator is within 5 % of each other, or the gap is explained.
  - **"Explained" means:** the cause is identified and measured, and then either `ksp_sim` is
    changed to close the gap, or the gap is shown not to change the ranking of two ascents.
    #29 and #30 rely on that ranking.
  - Either way the result is recorded as a finding.
- **Needs nothing from Stage 0's learning work**, so it can start now. It turns the owner's
  check-it-in-the-game method into a measurement.

## Side stage K: Kitten Space Agency (KSA)
KSA is RocketWerkz's KSP successor, built with several former KSP developers and modders.
- **Status, checked 2026-12-10 (time-sensitive, recheck before relying on it;
  [press release](https://www.gamespress.com/Kitten-Space-Agency-Celebrates-One-Year-of-Pre-Alpha)):** free, in public
  pre-alpha since 14 November 2025, on Windows and Linux, and
  moddable in C#/.NET from the start.
- **What it simulates:** a simplified real solar system, not the Kerbol system.
- **What is missing:** aerodynamics and vehicle building are still announced additions.
- **External control:** community mods already exist (KittenRemoteControl, Kitten Proto-Link),
  but the game changes between builds and they can fall behind.

**Why it is worth a side stage:**
- **A second real target tests whether the bridge and the vehicle and body descriptions are
  general.** If they only fit KSP1, they are not "any rocket".
- **It is the platform with a future,** where KSP2 has none.
- **Its Linux build** might suit long unattended runs. That is only a hope until K0 tries it:
  native Linux builds started in February 2026 and were then described as untested and rough
  ([GamingOnLinux](https://www.gamingonlinux.com/2026/02/kerbal-space-program-spiritual-successor-kitten-space-agency-now-providing-linux-builds)).

- **K0, now, small:** a spike through an existing KSA mod. Read the vessel state, set the
  throttle, log a short flight. The aim is to learn what the `bridge` interface must abstract
  before Stage 1 fixes it to kRPC's shape. Record the result as a finding.
- **K1, after Gate 1:** a KSA backend for the `bridge`, written as our own mod if the existing
  ones don't fit. Stage 2's body description then covers KSA's solar system.
- **Gate K:** the scripted controller from Stage 1 flies an ascent to orbit in KSA through the
  same `bridge` interface it uses for KSP1, with a calibration report like Gate 1's. Until KSA
  has aerodynamics, the gate covers vacuum bodies and the calibration notes the gap.
- **Risks:**
  - pre-alpha churn: pin a KSA build per run, and record it with the results;
  - mods breaking between builds;
  - a different solar system, so everything named "Kerbin" must come from the body description.

## Side stage D: KSPDG, a validator we don't control
[KSPDG](https://github.com/mit-ll/spacegym-kspdg) (Kerbal Space Program Differential Games) is
an open-source (MIT licence) suite of orbital challenge problems, played in KSP1 through kRPC.
Its README says only "© 2024 Massachusetts Institute of Technology"; it comes from MIT Lincoln
Laboratory ("The MIT-LL hosted the Kerbal Space Program Differential Game challenge (KSPDG)",
[arXiv 2404.00413](https://arxiv.org/abs/2404.00413), section 2.1). Its README shows how to
"evaluate agents for scoring purpose in the AIAA SciTech 2024 Challenge". The later "Capture the Satellite" competitions, "a
collaboration between AIAA and MIT Lincoln Laboratory", are "based on the Kerbal Space Program"
([Aerospace America](https://aerospaceamerica.aiaa.org/institute/gotcha-students-capture-malfunctioning-satellite-in-spacecraft-control-exercise/),
2026-01-16); that article does not name KSPDG.
- **Status, checked 2026-12-14 (time-sensitive, recheck before relying on it):**
  - **Scenario groups:** pursuit-evasion (`pe1`), lady-bandit-guard (`lbg1`) and
    sun-blocking (`sb1`). Some environments are private-source and need the full install,
    with Julia.
  - **Needs:**
    - KSP1 1.12.5, the README's installer (`setup_kerbal_space_program_1.12.5.03190…`), with
      the Making History expansion; the owner has both (2026-12-14);
    - the full kRPC (0.5.4 when checked);
    - PhysicsRangeExtender.

    Written on macOS; partly tested on Ubuntu 18.04.
  - **Action:** a thrust command held for a duration, not a Δv. `burn_vec` is
    `[x, y, z, seconds]`:
    - `vec_type` 0 gives the vector as throttle values, 1 as thrust in N;
    - `ref_frame` 0 is the agent vessel's right-handed body frame, 1 `rhcbci` (celestial-body
      centred inertial) and 2 `rhntw` (the orbital NTW frame).

    Converting a helmsman's Δv order (#59) into this thrust-and-duration command is part of
    D1. Whether the command behaves like our exact executor is checked in D0.
  - **Scoring:** `kspdg-evaluate` reports:
    - closest approach;
    - fuel used per agent;
    - a distance-speed product;
    - a weighted score.
- **The competition record:**
  - 2026 (SciTech 2026, the third Capture the Satellite): "the winning team did not rely on an
    AI approach but used classical orbital mechanics" (Aerospace America, above).
  - 2024: an LLM agent "was ranked 2nd in the KSPDG challenge" (arXiv 2404.00413). Its authors
    judge KSPDG unsuited to RL training: the KSP engine "lacks the capacity for the parallel,
    accelerated, and headless operations essential for extensive faster-than-real-time RL
    training". KSPDG's README agrees: it provides "evaluations environments, _NOT_ training
    environments".

**Why it is worth a side stage:**
- **It is a validator we don't write.** Its scenarios, evaluator and score were fixed by
  someone else, so it checks that our own gates are not shaped to what we already do well.
- **It flies in real KSP, in 3-D,** against opponents, which `ksp_sim` does not model.
- **It tests the layered agent at its most natural:** a captain choosing a strategy against an
  opponent, and a helmsman ordering burns that KSPDG executes.
- **The competition record supports this repository's order:** scripted first, learning only
  where it pays.

**Steps:**
- **D0, now, small, on the owner's machine.** The owner runs every install; KSPDG and its
  dependencies are downloaded code (CLAUDE.md, Security).
  - **Its own virtualenv, in its own directory** outside this repository. KSPDG is installed
    from a pinned commit, not `@main`, and the kRPC Python package is pinned to the kRPC
    server's version. The pins are recorded with the finding.
  - **The light-weight install only.** `pe1` is open source and needs nothing more. The
    private-source environments need the full install and Julia (`kspdg-install-julia-deps`,
    and juliaup through `curl … | sh`); D0 skips them.
  - **Before the first run, check what `kspdg-evaluate` sends, and to whom.** The README says
    agents "are evaluated locally on particapants' own computers", that results go to "a
    `results/` directory in the working directory", and that "This results file will then be
    sent to the authentication and scoreboard server for official ranking"; the upload
    instructions "WILL BE EMAILED TO PARTICIPANTS". Its config holds a "user name and pass key
    for authentication on the public leaderboard", and the results file carries `user_id` and
    `user_key`. Read `kspdg-evaluate`'s code at the pinned commit for network calls. If it sends anything by
    default, turn that off for D0.
  - **No pass key, user key or token goes into this repository.** D0's config uses placeholder
    values, and a results file quoted in a finding has `user_id` and `user_key` removed.
  - **Run** the "Hello KSPDG" pursuit example and `kspdg-evaluate` on one `pe1` scenario.
  - **Record:**
    - the wall-clock time of an episode;
    - the kRPC command loop's latency (Stage 1 measures the same loop first);
    - whether the scenarios are coplanar, i.e. how far a 2-D model can go;
    - whether one thrust-and-duration command gives the Δv our exact executor would;
    - which way `weighted_score` is better, from the evaluation code at the pinned commit (the
      README does not say).

  It needs nothing from Stage 0's learning work. Record the result as a finding.
- **D1, a scripted agent:** classical relative-motion guidance for `pe1`, scored with
  `kspdg-evaluate` against KSPDG's example agents. This is the bar, as the scripted helmsman is
  for Gate 0a. By the 2026 result, it may be competitive by itself.
- **D2, after Gate 1 and B5:** the layered agent.
  - The captain picks a strategy for the opponent's behaviour.
  - The helmsman orders burns through KSPDG's action.
  - Training happens in `ksp_sim`, calibrated against KSPDG, because KSP's real time makes
    episodes in KSPDG scarce.
  - A learned layer is kept only where it beats D1.

**Gate D:**
- **Scenarios:** named before the runs, scored with `kspdg-evaluate`, and reported with
  KSPDG's version, the scenarios and the seeds (CLAUDE.md, Results).
- **Metric:** `kspdg-evaluate`'s `weighted_score`, in the direction D0 reads from the
  evaluation code. Gate D is not run until that direction is written here.
- **Episodes:** 5 per scenario per agent, unless D0's episode time or the score's spread calls
  for another number. The count is fixed in the PR that predicts the run.
- **"Beats"** means a better mean `weighted_score` over those episodes, by more than the score's
  run-to-run spread: the larger of the two agents' ranges (max − min) over the same episodes
  (CLAUDE.md, Results; L2). A margin inside the spread is a tie.
- **Pass:**
  - D1's scripted agent beats KSPDG's example agents on every named scenario;
  - a learned layer is kept only if it beats D1's score on the same scenarios.

  If none does, that is a finding, and D1 stays the agent, as in Stage 3.
- **The competition:** entering an edition is the owner's call. No 2027 edition had been
  announced on the challenge's pages when this was written.

**Risks:**
- **Real-time KSP:** an evaluation episode costs wall-clock minutes, so evaluation, not
  training, is the scarce resource.
- **3-D:** `ksp_sim` is planar. D0 says how much of KSPDG a 2-D or relative-motion model covers.
- **Scores are sent out:** the results file is meant for an authentication and scoreboard
  server. D0 checks what is sent before the first run, and keeps keys out of the repository.
- **Version churn:** KSPDG, kRPC and KSP versions are pinned per run and recorded with the
  results.
- **KSPDG's cautions:** don't switch the spacecraft focus by hand during an evaluation, and
  don't overwrite its mission save files.

## Stage 2: any vehicle, flown without learning
- **Vehicle parameterisation:** `ksp_sim` builds its rocket from a description: stages, mass,
  thrust, Isp, drag area and inertia. Stage 1's bridge produces that description from KSP.
- **Generic guidance:** a direct trajectory optimiser for the ascent, plus apsis-based orbital
  burns. It also provides the true optimum that learned policies are measured against.
- **Gate 2:** across a set of randomised vehicles in `ksp_sim`, and ≥ 3 different designs in
  KSP, the generic guidance reaches orbit with no per-design tuning. The set covers TWR,
  staging and Isp ranges stated in advance.

## Stage 3: learning where it pays
- Policies trained across randomised vehicles, conditioned on the vehicle description.
- Run as ensembles, with disagreement used as an uncertainty signal and the Stage 2 guidance
  as the fallback.
- **Gate 3:** on vehicles held out from training, the learned layer matches or beats Stage 2
  on **a measure named before training** (Δv, success rate or robustness). Choosing the
  measure after the run is the best-of-many problem Gate 0a closed for seeds. If it never does, that is a
  finding, and Stage 2 stays the controller.

## Stage 4: the mission layer
- An agent, or a voting panel, with the bridge as its tool. It plans the mission, decides
  staging, aborts and transfers, and handles the unexpected.
- Every decision is logged with its reasons, so decisions can be scored afterwards like
  predictions.
- **Starts from Track B:** the designs that won in 2-D are the ones brought to KSP.
- **Gate 4:** flies a set of missions on new designs, named before the runs, with no human
  input. It completes ≥ N/M of them, with N/M set in advance. Every failure is either recovered
  by the fallback or caught as unsafe and aborted, never left uncontrolled.

## Later, and not yet planned
- **3-D:** plane changes, rendezvous, landings. An equatorial launch is close to 2-D, but these
  are not.
- **Other bodies, atmospheres and mods** (e.g. Realism Overhaul).
- **KSP2:** not planned. Its development has stalled, and its RPC port
  ([krpc2](https://github.com/krpc/krpc2)) is archived, with nobody actively developing it. KSA (Side stage K) is the successor target instead.

## Estimates, scored at each gate
Estimates are predictions, so they follow CLAUDE.md's "predict, then run": written before the
work, scored when a gate is met, and never edited afterwards. Over time, the scored rows say
how fast the project really moves, and whether it speeds up or slows down.

**The unit is the active day:** a calendar day (UTC) with at least one merge commit on
`main`'s first-parent line. It counts days, not hours: an evening with one merge is a day. That
makes it coarse, but anyone can count it from git, the same way every time.
- **Stage 0's gates** count every active day, except days whose only merges come from a
  parallel or later stage's branches (`stage-1/` … `stage-4/`, `k0/`, `k1/`, `d0/` … `d2/`,
  `b3/` … `b6/`).
- **Every other gate** counts the days with a merge from its own stage's branches.
- **Squash and rebase merges leave no merge commit,** so the command does not see them. None
  has been used: every PR so far reached `main` in a merge commit, its own or another's (#54
  and #55 came in through #56's, #69 through #64's; GitHub lists #54's head, with one parent,
  as its "merge commit"). If one is ever used, the scoring PR adds its day by hand, under the
  stage its branch names, and says so.

Stage 0's days in a range, here from 2026-12-14 through a gate's tag date:
```sh
TZ=UTC git log origin/main --merges --first-parent \
    --since="2026-12-14 00:00:00 +0000" --until="<tag date> 23:59:59 +0000" \
    --date=short-local --format='%cd %s' \
  | grep -vE 'from [^/ ]+/(stage-[1-4]|k[01]|d[0-2]|b[3-6])/' | cut -d' ' -f1 | sort -u | wc -l
```
The range is inclusive: both its first and its last day count. A day on which one gate is tagged
and the next one's counting starts counts for both. For another gate, keep its own prefix with
`grep -E` instead.

**The pace the first estimates rest on:**
- 2026-12-08 to 2026-12-13: 6 active days, 39 merged PRs in 36 merge commits.
- In those days, the vehicle was fixed and the physics frozen (C2), and the flat agent was tried
  over 12 links and paused (C1).
- The layered agent went from its first learned helmsman, 1/24 on target (C5 link 2,
  2026-12-12), to 28/40 (link 5, 2026-12-13).

Later stages have more unknowns, so their estimates are discounted further from that pace, and
their confidence is lower.

**Written 2026-12-14** by the cloud Claude session at `main` = `afbeab6` (#79), and revised in
its review; they stand from the date the owner merged them.

| gate | estimate, active days | counted from | cumulative from 2026-12-14, serial path | confidence | what decides it | scored |
|---|---|---|---|---|---|---|
| Gate 0a | 2–5 | 2026-12-14 | 2–5 | moderate | Seeds 1–3 need +3, +1, +0 episodes on target (C5 link 5): 2–4 more arms. The seed-to-seed spread (±4 of 40) is as large as the gains. | 3 (2026-12-14 to 2026-12-16, by the command above): **held**. Met on the first day (C5 link 10, `e85b7d4`), tagged on the third. |
| Gate 0p | 3–7 | Gate 0a's tag | 5–12 | moderate | A scripted pilot that turns is engineering. The risk: the helmsman relies on the exact executor and needs retraining. | |
| Gate 0b | 5–15 | Gate 0p's tag | 10–27 | low | The atmosphere and the long horizon broke C1. The layered agent is untested on the ascent. | |
| Gate 1 | 5–15 | its first `stage-1/` merge | parallel | low | KSP runs in real time on the owner's machine, so this stage costs the owner's hands-on time more than agent time. | |
| Gate K | 3–10 | Gate 1's tag | parallel | very low | How mature KSA's modding is by then. The K0 survey alone: 1–2. | |
| D0 and D1, KSPDG (Side stage D) | 3–8 | its first `d0/` merge after the roadmap PR that adds Side stage D (a `process/` branch, so it starts no clock) | parallel | low | Installing KSPDG and timing it is small; a scripted relative-motion agent that beats KSPDG's examples is the work. Real-time KSP makes every evaluation slow. | |
| Gate D, KSPDG | 10–25 after D1 | Gate 1's and B5's tags, whichever is later | parallel | very low | Whether a learned layer beats D1 at all; the 2026 challenge was won without one. | |
| Gate B (B3–B6) | 20–50 | its first `b3/` … `b6/` merge | parallel | low | Each skill repeats Stage 0's path at a smaller scale; landing and docking are the hard ones. B1 and B2 are Stage 0's work. | |
| Gate 2 | 15–30 | Gate 0b's or Gate 1's tag, whichever is later | 25–57, if Gate 1 is tagged by Gate 0b; later if not | low | A rocket built from a description, guidance robust across designs, and ≥ 3 designs flown in KSP. | |
| Gate 3 | 20–60 | Gate 2's tag | 45–117 | very low | Research risk. It may end in a finding that Stage 2's controller is enough; that still scores the gate. | |
| Gate 4 | 30–90 | Gate 3's tag | 75–207 | a guess | Open-ended. | |

**The cumulative column** adds each estimate to the one before it, low ends and high ends
separately, along the serial path Gate 0a → 0p → 0b → 2 → 3 → 4: 2–5, 5–12 (+3–7), 10–27
(+5–15), 25–57 (+15–30), 45–117 (+20–60), 75–207 (+30–90). It assumes the parallel stages (1,
K, D, B) finish before the serial gate that waits on them. Gate 2 waits on Gate 1, so if Gate 1
is tagged after Gate 0b, every cumulative figure from Gate 2 on moves later by that gap. No
slack is added.

**Scoring:**
- The PR that tags a gate fills in its `scored` cell: the count of active days, the command's
  date range, and **held** (inside the range) or **refuted** (outside), with the main reason
  in one line.
- The PR also adds the ratio of actual to the range's midpoint to the slope line below. Above 1
  is slower than estimated.
- **Re-estimates never overwrite a row.** A new estimate is a dated line under the table, with
  its reason. The old row stays, like a refuted link in `FINDINGS.md`.
- **If two gates in a row score outside their range in the same direction,** re-estimate every
  gate not yet met, using the measured ratio.

**Slope** (actual / midpoint, per scored gate): Gate 0a 3 / 3.5 = 0.86.

**In calendar terms**, two conversions:
- **At the measured pace,** 7 active days in 7 calendar days (2026-12-08 to 2026-12-14), the
  serial path is calendar days one for one: Stage 0 (Gate 0b) in 10–27 days, Gate 4 in 75–207
  days, about 2½–7 months.
- **At an assumed sustainable pace of two active days a week,** Stage 0 takes 5–14 weeks
  (roughly 1–3 months), and Gate 4 takes 38–104 weeks (roughly 9 months to 2 years). This is
  an assumption, not a measurement. The reasons: the first week was a start-up burst, with
  several agent sessions working in parallel and the owner merging every day; every PR waits
  for the owner's merge; and from Stage 1 on, KSP runs in real time on the owner's machine.
  The slope line will replace the assumption once gates are scored.

## Open questions
- **Stage 1 tooling:** kRPC directly, or kRPC with MechJeb (KRPC.MechJeb) as a reference autopilot?
- **Where does control live?** Can an external controller close an attitude loop over kRPC, or
  over a KSA mod, at the rate the vehicle needs? Stage 1's and K0's first measurement decides.
- **Does Stage 2 need a learned component at all,** or is the fallback good enough to be the
  answer? Stage 3's gate decides.
- **How large must the Stage 2 vehicle set be to count as "any rocket"?**

## Changes
- 2026-12-17: Gate 0p's X set to 17 % (C5 link 20, #120): the scripted pilot that turns flies
  Gate 0a's orders 8/8, its largest per-episode excess +16.31 %; X bounds every episode on
  target on both sides (the owner, 2026-12-17).
- 2026-12-16: Gate 0a met: the owner tagged `gate-0a` at `e85b7d4` (C5 link 10). Its estimate is
  scored: 3 active days against 2–5, held; slope 0.86 (#117).
- 2026-12-14: Side stage D (KSPDG) added, at the owner's suggestion: an outside validator in
  real KSP, with a scripted agent first (D1), and a learned layer only where it beats it (D2).
- 2026-12-12: Gate 0p compares total Δv spent per episode (`dv_spent_mps`) from the same
  starts with the exact executor's reference, reports decisions, and is evaluated on the
  scripted helmsman's orders (#63 review).
- 2026-12-12: Gate 0p, the pilot, sits between Gate 0a and Gate 0b (#59): a pilot that turns
  flies Gate 0a's orders, scripted pilot first.
- 2026-12-12: Gate 0a counts a layered system (#59): a learned helmsman over the exact executor
  is enough, with the layers named in the result. The layer table maps #59's captain, helmsman and
  pilot. Chain C5 follows it.
- 2026-12-12: the physics freeze is declared at `05e1f1a`, the commit C1 link 9's control arm
  trained on. From there to `f2abb11` no physics file changed (`rocket.py`, `planet.py`,
  `physics.py`, `vehicle.py`, `parts.py`, `constants.py`). What changed are training and
  reward options, all off by default and checked to train bit-identically to their parents
  (#52, #54, #55, #56). Parts beyond the spreadsheet's empty mass (#44) are outside it.
- 2026-12-11: the attitude is inertial (#8). The scripted bars still hold: 8/8 and 64/64 on
  target, 73.7–448.2 and 31.2–538.6 m/s. Per episode, Δv moves by −9.6 to +6.0 m/s, except one
  41 m/s cheaper. Stage 0 now names the physics freeze. Details in FINDINGS C2, link 8.
- 2026-12-11: the vehicle wears its three nose cones, 0.2 t each, mass only (#44, part 2): pad
  408.1 t, one-stack Δv 5100 m/s. Gate 0a's scripted bar keeps 8/8 and 64/64 and its ranges.
- 2026-12-11: Δv left uses standard gravity, not Kerbin's: 0.0375 % lower, 5120 m/s at full
  load (#48).
- 2026-12-10: `evaluate` reports Gate 0a's Δv as `dv_spent_mps` (#42).
- 2026-12-10: Gate 0a's measurement exists: `evaluate` reports `on_target` (#36).
- 2026-12-10: the vehicle is one stack, as the craft is: nothing is dropped (#44). Gate 0a's
  evaluation starts are unchanged in count (8/8, 64/64); 49 of 72 scripted episodes are
  bit-identical, the rest within 2.6 % in Δv (measured on top of #38).
- 2026-12-10: Gate 0a's scripted bar re-measured: Δv as integrated thrust, and the trims take
  over once the periapsis is out of the air (#38).
- 2026-12-10: after the laptop session's second review:
  - Gate 0a names its whole evaluation and the scripted bar;
  - gates B, 3 and 4 name their measure and threshold before the runs;
  - KSA and KSP2 lines sourced.
- 2026-12-10: after the laptop session's review:
  - gates 0a, 0b and 1 tightened: seeds named before training, a bar for 0b, and "explained" defined;
  - Stage 1 starts by measuring the command loop;
  - Minmus moved to 3-D;
  - issues carry labels.
- 2026-12-10: Side stage K (Kitten Space Agency) added, at the owner's suggestion. Stage 1's
  bridge became an interface with one backend per game.
- 2026-12-10: Track B added, at the owner's suggestion: a family of 2-D skill agents (ascent,
  circularisation, landing, nearby and interplanetary transfers, docking) as a cheap testbed for
  decision trees, voting panels and captain/sub-agent designs.
- 2026-12-10: first version. The long-term goal was implicit until now: Stage 0's training
  problems absorbed the attention. Writing the goal down showed that Stage 1 does not depend
  on them.

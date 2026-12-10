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
- **Issues name their stage or skill**, e.g. "Stage 1" or "B3", so the issue list can be read
  against this file.

## Layers the end state needs
The stages build these layers in order of dependence.

| Layer | Decides | Rate | Built from |
|---|---|---|---|
| Mission | what to do: abort or continue, staging, which transfer | seconds to minutes | an agent or a voting panel with kRPC as its tool |
| Guidance | the trajectory to fly | about 1 Hz | trajectory optimisation, with learned parts where they help |
| Control | attitude and throttle now | physics rate, ~50 Hz in KSP | feedback control, possibly learned |

**A panel belongs in the mission layer.** Independent judges with a vote, or a rule that they
must agree, make slow, discrete decisions robust. Their disagreement is an uncertainty signal
that hands over to a conservative fallback. Averaging continuous controller outputs does not
work: two good manoeuvres can average to a bad one.

---

## Stage 0: one fixed rocket in the 2-D simulator *(current)*
The vehicle as `ksp_sim` defines it: payload to low Kerbin orbit.
- **Gate 0a, circularisation:** a learned policy flies stable orbits within ±5 km of 75 km from
  the hardest starts. The bar is ≥ 6/8 evaluation episodes on each of ≥ 3 training seeds.
  (#28, #31, #27, #16; chain C1)
- **Gate 0b, launch:** a learned policy flies from the pad to that orbit. Its Δv is compared
  with the best scripted ascent in the same simulator. (#7, #29, #30; chain C3)
- **Already met:** the scripted baseline flies both tasks at dt 0.1–2 s. (#20, #21, #25;
  chain C2)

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
| B4 | Transfer between nearby bodies (Kerbin ↔ Mun, Minmus) | missing | more than one body: patched conics with spheres of influence. The Mun's orbit is equatorial, so 2-D is close to exact. |
| B5 | Rendezvous and docking | missing, along with all of RCS | a second vessel; RCS translation thrusters; relative-motion observations; docking criteria (closing speed, alignment) |
| B6 | Interplanetary transfer (Kerbin ↔ Duna, etc.) | missing | the Sun as central body, planets on their orbits, transfer windows. Duna's inclination is small, so 2-D holds for a first version. |

**Order:**
- B1/B2 first, then B3 on the Mun and B4: together they give the first composed mission.
- B5 needs the most new simulator, so it comes after.
- B6 reuses B4's machinery at a larger scale.

**Gate B:** a composed mission (pad → Kerbin orbit → Mun transfer → landing) is flown in 2-D
by separate skill agents under at least two mission-layer designs, for example a decision tree
and a captain with sub-agents. They are compared on success rate, Δv, and how they handle an
injected failure. Each skill also flies its own task from its whole start set.

## Stage 1: the bridge to KSP, and calibration
Connect to KSP1 through kRPC, which runs on the owner's machine, not in a cloud session.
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
  - every model difference that matters is measured, with the Δv used in KSP and in the
    simulator within 5 % of each other, or the gap explained and recorded as a finding.
- **Needs nothing from Stage 0's learning work**, so it can start now. It turns the owner's
  check-it-in-the-game method into a measurement.

## Side stage K: Kitten Space Agency (KSA)
KSA is RocketWerkz's KSP successor, built with several former KSP developers and modders.
- **Status:** free, in public pre-alpha since 14 November 2025, on Windows and Linux, and
  moddable in C#/.NET from the start.
- **What it simulates:** a simplified real solar system, not the Kerbol system.
- **What is missing:** aerodynamics and vehicle building are still announced additions.
- **External control:** community mods already exist (KittenRemoteControl, Kitten Proto-Link),
  but the game changes between builds and they can fall behind.

**Why it is worth a side stage:**
- **A second real target tests whether the bridge and the vehicle and body descriptions are
  general.** If they only fit KSP1, they are not "any rocket".
- **It is the platform with a future,** where KSP2 has none.
- **Its Linux build** may suit long unattended runs.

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
  on Δv, success rate or robustness, and the claim says which. If it never does, that is a
  finding, and Stage 2 stays the controller.

## Stage 4: the mission layer
- An agent, or a voting panel, with the bridge as its tool. It plans the mission, decides
  staging, aborts and transfers, and handles the unexpected.
- Every decision is logged with its reasons, so decisions can be scored afterwards like
  predictions.
- **Starts from Track B:** the designs that won in 2-D are the ones brought to KSP.
- **Gate 4:** flies a stated set of missions on new designs with no human input. A failure
  is either recovered by the fallback or caught as unsafe and aborted.

## Later, and not yet planned
- **3-D:** plane changes, rendezvous, landings. An equatorial launch is close to 2-D, but these
  are not.
- **Other bodies, atmospheres and mods** (e.g. Realism Overhaul).
- **KSP2:** not planned. Its development has stalled, and its RPC port is not maintained. KSA (Side stage K) is the successor target instead.

## Open questions
- **Stage 1 tooling:** kRPC directly, or kRPC with MechJeb (KRPC.MechJeb) as a reference autopilot?
- **Does Stage 2 need a learned component at all,** or is the fallback good enough to be the
  answer? Stage 3's gate decides.
- **How large must the Stage 2 vehicle set be to count as "any rocket"?**

## Changes
- 2026-12-10: Side stage K (Kitten Space Agency) added, at the owner's suggestion. Stage 1's
  bridge became an interface with one backend per game.
- 2026-12-10: Track B added, at the owner's suggestion: a family of 2-D skill agents (ascent,
  circularisation, landing, nearby and interplanetary transfers, docking) as a cheap testbed for
  decision trees, voting panels and captain/sub-agent designs.
- 2026-12-10: first version. The long-term goal was implicit until now: Stage 0's training
  problems absorbed the attention. Writing the goal down showed that Stage 1 does not depend
  on them.

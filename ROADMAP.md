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
- **Issues name their stage**, e.g. "Stage 1", so the issue list can be read against this file.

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

## Stage 1: the bridge to KSP, and calibration
Connect to KSP1 through kRPC, which runs on the owner's machine, not in a cloud session.
- A `ksp_bridge` package that:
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
- **Gate 4:** flies a stated set of missions on new designs with no human input. A failure
  is either recovered by the fallback or caught as unsafe and aborted.

## Later, and not yet planned
- **3-D:** plane changes, rendezvous, landings. An equatorial launch is close to 2-D, but these
  are not.
- **Other bodies, atmospheres and mods** (e.g. Realism Overhaul).
- **KSP2:** not planned. Its development has stalled, and its RPC port is not maintained.

## Open questions
- **Stage 1 tooling:** kRPC directly, or kRPC with MechJeb (KRPC.MechJeb) as a reference autopilot?
- **Does Stage 2 need a learned component at all,** or is the fallback good enough to be the
  answer? Stage 3's gate decides.
- **How large must the Stage 2 vehicle set be to count as "any rocket"?**

## Changes
- 2026-12-10: first version. The long-term goal was implicit until now: Stage 0's training
  problems absorbed the attention. Writing the goal down showed that Stage 1 does not depend
  on them.

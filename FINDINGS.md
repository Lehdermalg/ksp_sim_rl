# Findings: the index

What the issues, PRs and runs established, kept so that the next piece of work starts from it
instead of rediscovering it. Read from the top and stop when you have what you need:

1. **[Progress](#progress)**: one table, one row per scored arm, on Gate 0a's evaluation.
2. **[Where each chain stands](#where-each-chain-stands)**: per chain, what we believe now, the
   best result, and what comes next.
3. **[Index](#index-one-line-per-link)**: one line per link and per lesson. Each one points
   into the full log.
4. **The full log**, `findings/C1.md` … `findings/C5.md`: every link as written and scored,
   with its scope, commits, seeds and evidence. Read a link there when its one line is not
   enough.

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
  hypothesis checked. A change reaches up to four places:
  - the link, in full, in `findings/Cn.md`;
  - its one line in the index below;
  - the chain's state, if what we believe, the best result or the next step changed;
  - the progress table, if a Gate 0a evaluation was scored.

  Reviewers check all four.
- **Lessons are the condensed part.** When a lesson holds across two chains, it is promoted to
  a rule in CLAUDE.md, and the lesson points to it.
- **Open questions** at the end of each chain's log are the queue. Pick work from there.
- **Link and lesson numbers are permanent.** A new lesson gets the next number, in the chain it
  came from.

## Progress
**Gate 0a's evaluation:**
- hardest starts, seeds 424242–424249, σ 0, judged at 4000 s;
- **on target** = stable with both apsides within ±5 km of 75 km;
- counts are summed over an arm's seeds;
- **the gate:** ≥ 6/8 on target on each of 3 seeds named before training (ROADMAP). **Met:**
  tagged `gate-0a` at `e85b7d4` on 2026-12-16 (C5 link 10).

**The scripted bars** on the same evaluation:
- the scripted pilot, 8/8 on target (C2 link 8);
- the scripted helmsman over the exact executor, 8/8 (C5 link 1).
- the scripted helmsman over a scripted pilot that turns, 8/8, Δv +9.9 % in total and at most
  +16.3 % per episode against the exact executor, which sets Gate 0p's X = 17 % (C5 link 20).

**Gate 0p** (the scripted helmsman's orders on the same evaluation, every episode on target on
both sides within 17 % of the exact executor's Δv, ≥ 6/8 on each of 3 seeds named before
training): not met. The first learned pilot gives 5, 5 and 8 of 8 on target on seeds 1–3, and 0,
0 and 5 of 8 within 17 % (C5 link 21). With the off-half throttle: 7, 8 and 8 on target and 7, 7
and 7 within 17 %. Seed 1 passes; seeds 2 and 3 fail on 424249 alone (C5 link 22). With the
log-scale order size as well: 8, 5 and 5 on target and 7, 4 and 4 within 17 %, and no seed passes
(C5 link 23).

| scored | arm | chain · link | commit | seeds | stable | on target | predictions held |
|---|---|---|---|---|---|---|---|
| 2026-12-10 | flat PPO, Euler and Verlet (#20) | [C1 · 1](findings/C1.md#c1-1) | `18ffacc`, `9fafcdd` | 3 × 2 integrators | 2/48 | not measured | – |
| 2026-12-10 | + #27's atmosphere taper | [C1 · 3](findings/C1.md#c1-3) | `eee52c7` | 3 | 8/24 | 0/24 (at 119–200 km) | refuted |
| 2026-12-11 | + #37, escape terminal | [C1 · 8](findings/C1.md#c1-8) | `5b9f7c7` | 3 | 4/24 | 0/24 | not refuted |
| 2026-12-12 | **control on the frozen physics** | [C1 · 9](findings/C1.md#c1-9) | `05e1f1a` | 3 | 0/24 | 0/24 | 7/9, both arms |
| 2026-12-12 | σ floor 0.06 | [C1 · 9](findings/C1.md#c1-9) | `70ba2ac` | 3 | 1/24 | 0/24 | (above) |
| 2026-12-12 | reward width k1 / k10 / k100, trained from the grazing start | [C1 · 10](findings/C1.md#c1-10) | `4501a86` | 3 each | 1 / 3 / 5 of 24 | 0 / 2 / 0 of 24 | 3/6 |
| 2026-12-12 | k10 + crash check at the episode's end | [C1 · 11](findings/C1.md#c1-11) | `c171224` | 3 | 2/24 | 0/24 | 0/5 |
| 2026-12-12 | k10 + gate / taper | [C1 · 12](findings/C1.md#c1-12) | `269420a` | 3 each | 4 / 1 of 24 | 0 / 0 of 24 | 4/5 |
| 2026-12-12 | **learned helmsman**, exact executor, k10 | [C5 · 2](findings/C5.md#c5-2) | `8be9524` | 3 | **17/24** | 1/24 | 2/6 |
| 2026-12-13 | learned helmsman, **Δv-to-target reward** (#66) | [C5 · 3](findings/C5.md#c5-3) | `9ec9b6b` | 5 | 24/40 | 0/40 | 1/4 scorable |
| 2026-12-13 | its k10 control, seeds 1–5 (1–3 are link 2's) | [C5 · 3](findings/C5.md#c5-3) | `8be9524` (1–3), `9ec9b6b` (4–5) | 5 | 26/40 | 1/40 | (above) |
| 2026-12-13 | Δv-to-target reward, 600 epochs | [C5 · 3](findings/C5.md#c5-3) | `9ec9b6b` | 3 | 14/24 | 0/24 | 4/6 |
| 2026-12-13 | Δv-to-target reward, **squared Δv encoding** (#76) | [C5 · 4](findings/C5.md#c5-4) | `e2ce9c0` | 5 | 37/40 | **22/40** (6, 4, 6, 3, 3) | 6/6 |
| 2026-12-13 | k10, squared Δv encoding | [C5 · 4](findings/C5.md#c5-4) | `e2ce9c0` | 5 | 40/40 | 14/40 (6, 0, 2, 3, 3) | (above) |
| 2026-12-13 | Δv-to-target, squared, **10 decisions** (#77) | [C5 · 5](findings/C5.md#c5-5) | `531c547` | 5 | 38/40 | **28/40** (3, 5, 6, 7, 7) | 6/6 |
| 2026-12-14 | Δv-to-target, squared, 10 decisions, **"done" as its own output** (#82) | [C5 · 6](findings/C5.md#c5-6) | `4dfebcd` | 5 | 30/40 | 23/40 (5, 2, 4, 5, 7) | 5/9 |
| 2026-12-14 | Δv-to-target, squared, 10 decisions, **trained on the exact coast** (`--coast kepler`), link 5's control | [C5 · 8](findings/C5.md#c5-8) | `94028ad` | 5 | 35/40 | 26/40 (4, 7, 3, 7, 5) | 4/5 |
| 2026-12-14 | the same, **seeds 6–8** (option (b)), trained on `kepler` | [C5 · 9](findings/C5.md#c5-9) | `94028ad` | 3 | 18/24 | 12/24 (6, 5, 1) | 3/5 |
| 2026-12-14 | its `verlet` twin: link 5's setup, seeds 6–8 | [C5 · 9](findings/C5.md#c5-9) | `94028ad` | 3 | 17/24 | 14/24 (7, 5, 2) | (above) |
| 2026-12-14 | Δv-to-target, squared, 10 decisions, `kepler`, **σ annealed 0.05 → 0.01** (#93); Gate 0a's bar met on seeds 1–3 | [C5 · 10](findings/C5.md#c5-10) | `e85b7d4` | 8 | 62/64 | **52/64** (7, 6, 7, 6, 7, 7, 6, 6) | 5/8 |
| 2026-12-15 | link 10's arm with **the burn direction as a 2-vector** (`--direction-encoding vector`, #100); 424249 on target in 3 seeds | [C5 · 12](findings/C5.md#c5-12) | `60dc7aa` | 8 | 62/64 | 51/64 (8, 7, 6, 6, 8, 7, 6, 3) | 8/12 |
| 2026-12-15 | the direction arm's **`verlet` twins**, seeds 2, 6, 7 (link 12's open question) | [C5 · 13](findings/C5.md#c5-13) | `a88e844` | 3 | 23/24 | 22/24 (8, 7, 7) | 5/5 |
| 2026-12-15 | the direction arm on **`verlet` for all 8 seeds**, against the same 8 on `kepler` | [C5 · 14](findings/C5.md#c5-14) | `a88e844` (seed 4 `60dc7aa`) | 8 | 59/64 | 58/64 (7, 8, 6, 8, 7, 7, 7, 8) | 8/9 |
| 2026-12-15 | the direction arm, `kepler`, with **a quarter of each epoch's starts drawn from those that need lowering** (`--oversample-class 0.25`, #104); 424249 on target in 2 seeds | [C5 · 15](findings/C5.md#c5-15) | `fb67524` | 8 | 63/64 | 53/64 (7, 6, 6, 8, 6, 6, 6, 8) | 5/10 |
| 2026-12-16 | link 12's arm with **named intents and "done" as a sixth choice** (`--intents`, #107; trained on #108's branch); 424249 on target in no seed | [C5 · 16](findings/C5.md#c5-16) | `8d9226a` | 8 | 32/64 | 16/64 (0, 2, 1, 3, 3, 2, 2, 3) | 5/17 |
| 2026-12-16 | link 16's arm with **a logarithmic Δv scale** (`--dv-encoding log`, #110; trained on #112's branch); 424249 on target in 2 seeds | [C5 · 17](findings/C5.md#c5-17) | `489fadd` | 8 | 55/64 | 43/64 (2, 6, 5, 6, 6, 5, 6, 7) | 10/11 |
| 2026-12-16 | link 16's arm with **potential-based shaping** (`--shaping potential`, #111; trained on #113's branch, closed unmerged); 424249 on target in no seed | [C5 · 18](findings/C5.md#c5-18) | `e72fcc1` | 8 | 31/64 | 13/64 (1, 2, 1, 2, 3, 1, 1, 2) | 6/12 |
| 2026-12-16 | link 17's arm with **potential-based shaping as well** (`--dv-encoding log --shaping potential`, #114; trained on #116's branch, closed unmerged); 424249 on target in 3 seeds | [C5 · 19](findings/C5.md#c5-19) | `6474725` | 8 | 56/64 | 33/64 (1, 8, 4, 6, 5, 2, 5, 2) | 11/15 |

The commit is the one the arm trained on, as its link states.

The rows above C1 link 9 flew the vehicle before the physics freeze: it dropped its tanks, had
no nose cones, and measured its attitude from local vertical. They are comparable with each
other, not with the rows below.

## Where each chain stands
### C1
**C1. Why does PPO on the circularisation task fail on most seeds?** (#28) Flat PPO: one
decision per second.
[Full log](findings/C1.md).
- **Status: paused for C5** (the owner, 2026-12-12).
- **Believed now:** two problems stack.
  - **Reach:** a burn of a few seconds has to be chosen ~1000 steps before the outcome shows,
    and a reward reaches only about 1/(1 − γ) ≈ 100 steps (L11).
  - **The reward:** it does not separate success from failure near the target or near the
    atmosphere (L2).

  The curriculum and σ are neither necessary nor sufficient for failure (links 5a, 5c and 9).
- **Best on the frozen physics:** 5/24 stable (k100) and 2/24 on target (k10), both trained
  from the grazing start (link 10). Before the freeze, #27's taper had 8/24 stable, all at
  119–200 km (link 3).
- **Next, when resumed:** the gate with a scaled-down taper below it, from the grazing start
  (link 12's rule).

### C2
**C2. Is the scripted baseline a sound proof of the simulator?** (CLAUDE.md, Verification)
[Full log](findings/C2.md).
- **Status: yes, at the physics freeze** (`05e1f1a`).
- **Best:** the scripted pilot flies Gate 0a's evaluation 8/8 and seeds 1000–1063 64/64 on
  target. The mission from the pad makes 2 burns in orbit at dt 0.1–2 s.
- **Open:** 97 % of the scripted Δv is the velocity law lifting a periapsis out of the air
  (link 7, #43). #29's comparison inherits that overhead.

### C3
**C3. What does the cheapest ascent look like, and can a learner find a cheaper one?**
(#7, #29, #30) [Full log](findings/C3.md).
- **Status: waiting for Gate 0p** (Gate 0a met: `gate-0a` at `e85b7d4`, 2026-12-16; ROADMAP:
  Gate 0b follows Gate 0p).
- **Believed now:**
  - the vehicle matches the craft (link 5);
  - drag hardly matters for it (link 2);
  - a cheaper pitch program than the scripted one probably exists: ~3390 against ~3450 m/s,
    not yet reproduced here (link 3).
- **Next:** #29, the launch baseline; then #30, the launch reward and horizon.

### C4
**C4. Process lessons, from mistakes, ours included.** [Full log](findings/C4.md). Lessons
L5–L8; the other lessons sit in the chains they came from.

### C5
**C5. Can a layered agent fly the manoeuvre that one per-second policy did not?** (#59)
[Full log](findings/C5.md).
- **Status: active.**
- **Believed now:** with a few decisions per episode, C1's reach problem is gone. Under the
  linear Δv encoding the learned helmsman stopped one burn short (links 2 and 3). The squared
  encoding, which gives small orders more of `u1`'s range, ended that: 22/40 on target with
  `dv` (link 4). That supports the hypothesis that the finishing burn sat too close to "done",
  but doesn't isolate it: squared also moved the untrained mean order from 444 to 198 m/s and
  coarsened the large burns. The policy then stopped ordering "done" at all and ran to the
  cap. 10 decisions instead of 5 gave 28/40 pooled, from 22/40; per seed the change runs from
  −3 to +4, and seeds 1–3 went from 16 to 14 (link 5). Its misses now come from the 4000 s
  window it cannot see, small trims that fall short, and one start (424249) that no run
  reaches. With "done" as its own output the policy stops again (32/40 episodes), which fits
  the shared number being what kept it from stopping; but it stops short of the band. Its
  stop follows the Δv still needed, so it stops at a 68–70 km periapsis as readily as at a
  stable near miss, though the reward halves the decaying orbit: 10/40 end decaying (link 5:
  2), and on target falls to 23/40 (link 6). Gate 0a is not met (3, 5, 6 of 8 on seeds 1–3 in
  link 5). Links 1–6 coast on Verlet steps; flown with the exact two-body coast instead, link
  5's policies give the same 28/40, all 40 outcomes agreeing (link 7). Trained on that coast,
  link 5's setup gives 26/40 on target and 35/40 stable on 5 seeds, at about a third of the
  time; the shortfall is the 70 km failure, mostly in one seed, and every outcome agrees
  under Verlet (link 8). Seeds 6–8 on both coasts find no coast effect: over 8 seeds, 38/64
  on target trained on the exact coast against 42/64 on Verlet, 53/64 stable against 55/64,
  both within 1 SE. The weak seed (seed 3 on one coast, seed 8 on both) moves with the
  training run, not with the coast (link 9). Annealing σ from 0.05 to 0.01 over training
  gives 52/64 on target and 62/64 stable on 8 seeds, 6–7 per seed, and the 70 km decays nearly
  vanish (2 against 11). By the rule fixed beforehand that is inconclusive (+14 against a
  threshold of 16.4, near the 56/64 ceiling that start 424249 sets), but it meets Gate 0a's bar
  on seeds 1–3 (7, 6, 7 of 8), under both coasts (link 10). Start 424249, and every start whose
  apoapsis begins at 105 km or above (4.2 % of training's), stays off target because the
  policies never order a retrograde burn. All 8 seeds' burn directions stay between radially in
  and radially out, never past them, and seeds 1–3's sit in one quadrant, prograde to radially
  out. Forcing the retrograde burn fixes the episode. The 70 km halving punishes trying
  it only at σ 0.05 (link 11). With the direction as a 2-vector, retrograde becomes reachable
  and 5 of 8 seeds order it, but only 3 use it to reach the class (55, 10 and 33 of 64; 98/512
  against 0/512, inconclusive) and 424249 (on target for the first time). Gate 0a is unchanged
  (51/64 against 52/64, not meaningful), and one seed settles at 80 km instead (link 12). The
  `verlet`-trained audit seed reaches all 64 class starts where its `kepler` twin reaches none.
  `Verlet` twins of three `kepler` seeds that reached none put the class on target in 1 of 3, which
  the rule fixed beforehand reads as seed spread, not a training-coast effect (link 13). With all
  8 seeds trained on `verlet` against the same 8 on `kepler`, the needs-lowering starts are 246
  against 172 of 768, not meaningful; whether a run learns the class follows its training path,
  not its seed or its coast (seed 1: 55 on `kepler`, 0 on `verlet`; link 14). Drawing a quarter of
  each epoch's starts from those that need lowering gives 182 against 172 of 768 on them and
  53 against 51 on Gate 0a, both not meaningful. It concentrates rather than spreads: 2 of 8
  seeds solve the region (90 and 89 of 96, the class 64 and 61, Gate 0a 8/8), and the other six
  order no retrograde burn there at all (link 15). Named intents with "done" as a sixth choice
  cost: Gate 0a falls to 16 against 51 of 64, meaningfully, and needs lowering is 45 against
  172, inconclusive. The choice collapsed early to raising the periapsis and stopping, and the
  policies stop off target; flown on by the scripted helmsman, every one of those 761 stops
  reaches the target and pays at least 0.13 more, so the stop is learned, not paid for. `dv`
  doesn't separate the band's edge (0.03 across 80 → 81 km), and at σ 0.05 a small finishing
  burn is no better a bet than stopping at a stable near miss (link 16). A logarithmic Δv scale, which makes
  small burns precise, works against that arm: Gate 0a 43 against 16 of 64, early stops 15
  against 45, and "done" never takes over in training. Needs lowering reaches 319 of 768 in 4
  seeds of 8; Gate 0a stays below link 15's 53 (link 17). Potential-based shaping, which credits each
  decision at once and leaves the optimum unchanged, has no effect against link 16's arm: Gate 0a
  13 against 16, early stops 50 against 45, and "done" takes over in training as before. With
  link 17, that fits the stop being the bet, not slow credit, on one arm each (link 18). The
  two together give Gate 0a 33 against the log scale's 43, inconclusive; no departure from
  additivity is detected (early stops and needs lowering additive, Gate 0a inconclusive and
  leaning sub-additive), on one seed set, with one seed that never learned to fly (link 19). A
  scripted pilot that turns flies the gate's orders 8/8 at +9.9 % Δv (link 20). The first
  learned pilot, trained on a per-order score, doesn't meet Gate 0p: it never holds the throttle
  at zero while it turns, so small first orders are spent at about 90° off. Its large first
  orders are about level with turn-first (link 21). With the lower half of its throttle output
  mapped to engine off, it is better on the gate and in development (U = 64 and 59 of 64, 8
  seeds), and seed 1 passes. Seeds 2 and 3 fail on 424249 alone: the pilot waits before
  igniting, but not long enough on a small order (link 22). The order's size on a log scale
  doesn't lengthen that wait, and splits the seeds. In 4 of 8, the large first burns leave the
  periapsis deep in the atmosphere. Every such crash at the gate passes through #109's early
  `coast_to` return, but a coast without it crashes them all the same: the first burn is the
  cause. The per-order score prices such a burn at only −0.12 to −0.31. Against link 22 it is
  inconclusive, leaning worse (link 23).
- **Best,** by the pooled count: the direction arm with oversampling, trained on the exact
  coast: 53/64 on target and 63/64 stable on seeds 1–8, 7, 6, 6 on the gate's seeds 1–3 (link
  15), one above link 10's 52/64 and 62/64, not meaningful. The best single policies are
  `helm-over-s4` and `-s8` (link 15) and `helm-dir-verlet-s4` (link 14): Gate 0a 8/8 with
  424249, the class 64, 61 and 64 of 64, needs lowering 90, 89 and 88 of 96. Link 17's log
  scale "works" against link 16's arm, not on the gate: 43/64.
- **Next:** the shaping arm (#113, against link 16's arm) has no effect (link 18), and the
  combined arm (#116) is inconclusive against link 17's, with no departure from additivity
  detected (link 19). The owner kept the log scale and dropped shaping, as unproven: #113 and
  #116 were closed unmerged, `--shaping` is not on `main`, and `--dv-encoding log` is (C5, Open,
  Decided). Which arm comes next is the owner's. `--intents` stays off by default (link 16). The rule's fallback from link 15, target altitudes of
  80, 85 and 90 km, still stands. Gate 0a is met: the owner tagged `gate-0a` at `e85b7d4` on
  2026-12-16 (C5 link 10; ROADMAP). The clock in the
  observation (#91) stays parked. Arms train with `--coast kepler`, each cross-checked with
  Verlet, one audit seed per arm also trained with Verlet, and a full Verlet re-run if they
  disagree (the owner, 2026-12-14; C5, Open). Gate 0p is next (the owner, 2026-12-16): its
  scripted pilot that turns flies Gate 0a's orders 8/8 and sets X = 17 %, on every episode on
  target on both sides (link 20; the owner's choices, C5, Open, Decided). The first learned
  pilot (#124, 8 seeds) does not meet it (link 21). Nor does the off-half throttle (#126, 8
  seeds), though seeds 1 and 5 pass and seeds 2 and 3 fail on 424249 alone (link 22). Nor does
  the log-scale order size (#128, 8 seeds), where no seed passes. In 4 of 8 seeds, first burns
  leave the periapsis deep in the atmosphere; #109's early return is on their path, but without
  it they crash all the same (link 23). Whether to go on, and how, is the owner's.

## Index: one line per link
### C1 index
| link | status | one line |
|---|---|---|
| [1](findings/C1.md#c1-1) | observed | 6 runs on the old vehicle: 2 keep training reward ≥ 0.95, 2/48 stable in evaluation. Two failure modes: "engine never lights" and "engine stays on". |
| [2](findings/C1.md#c1-2) | observed | 0.994 reward/step accepts a periapsis down to ~53 km: decaying orbits pass (#16). |
| [3](findings/C1.md#c1-3) | refuted | #27's taper: 0, 8 and 0 of 8 stable. Seed 2 is stable at 119–200 km; the failing seeds escape. |
| [4](findings/C1.md#c1-4) | observed | The reward's 1/e width is ~213 km; a trajectory into the ground scores 0.905. |
| [5](findings/C1.md#c1-5) | hypothesis | Curriculum saturation drives σ to its floor and traps the throttle in its dead-zone. |
| [5a](findings/C1.md#c1-5a) | observed, not discriminating | All 7 failures came after saturation, and so did the 2 runs that held. |
| [5b](findings/C1.md#c1-5b) | observed | "Engine never lights": the throttle mean sits deep in the off zone. It does not explain "engine stays on". |
| [5c](findings/C1.md#c1-5c) | observed | Failures without saturation (link 8's seed 2, link 9's sig06-s2): saturation is not necessary. |
| [6](findings/C1.md#c1-6) | supported in 1 of 2; fixed (#37) | An over-optimistic critic bootstrapped escapes in one run, not in another; escape made terminal (#37). |
| [7](findings/C1.md#c1-7) | hypothesis, untested | Learning rate, KL early stop, value normalisation. |
| [8](findings/C1.md#c1-8) | not refuted | #37 alone doesn't change how often runs turn to escaping; 4/24 stable, 0 on target. |
| [9](findings/C1.md#c1-9) | 7/9 held | Frozen-physics control 0/24 stable. A σ floor of 0.06 gives 1/24 and doesn't move "engine never lights". From two starts, doing nothing pays best. |
| [10](findings/C1.md#c1-10) | 3/6 held | Width k1/k10/k100 from a fixed grazing start: a narrow reward is found from close. No width separates a periapsis just under 70 km from one just over. k10 becomes the base. |
| [11](findings/C1.md#c1-11) | 0/5 held | A crash check at the episode's end doesn't reach a burn 1050 steps earlier (L11). |
| [12](findings/C1.md#c1-12) | 4/5 held | Neither a per-step gate nor #27's taper beats the control from the grazing start. The taper is not built in. |

### C2 index
| link | status | one line |
|---|---|---|
| [1](findings/C2.md#c2-1) | fixed (#17, #20) | Euler faked eccentricity. Verlet, with the propellant drawn mid-step, is second order. |
| [2](findings/C2.md#c2-2) | fixed (#18, #21) | 11–12 correction burns in orbit became 2 apsis trims. |
| [3](findings/C2.md#c2-3) | fixed (#22, #25) | The attitude loop never settled at dt 1. A braking curve flies dt 0.1–2. |
| [4](findings/C2.md#c2-4) | fixed (#38, #41) | From above target the velocity law cost 1.9–13× Hohmann and dipped into the air. The trims now take over earlier. |
| [5](findings/C2.md#c2-5) | observed | The overhead costs propellant, not orbits: 8/8 and 64/64 on target. This is Gate 0a's scripted bar. |
| [6](findings/C2.md#c2-6) | observed; fixed (#42, #48) | Δv taken from differences of Δv left undercounted staging (253 against 461 m/s). Δv is integrated thrust now. |
| [7](findings/C2.md#c2-7) | observed | 97 % of the scripted Δv is the velocity law lifting a periapsis out of the air (#43). |
| [8](findings/C2.md#c2-8) | fixed (#8, #50) | The attitude is inertial; the bars are unchanged. |

### C3 index
| link | status | one line |
|---|---|---|
| [1](findings/C3.md#c3-1) | observed | The owner's spreadsheet chose a fuel-saving in-game ascent, despite 4–12× drag area and formula errors (a·g for a·t, no −v_h·v_v/r term). |
| [2](findings/C3.md#c3-2) | observed | Drag is negligible for this vehicle (18 m/s, peak 3 % of g); full throttle is right. |
| [3](findings/C3.md#c3-3) | observed, outside work, not reproduced | The best cosine pitch program is ~3390 m/s, against ~3450 for the scripted ascent (#29). |
| [4](findings/C3.md#c3-4) | observed | The reward values 210 m/s saved less than reaching orbit 1 s sooner (#30). |
| [5](findings/C3.md#c3-5) | fixed (#44–#49) | The vehicle wasn't the craft: it dropped 30 t of tanks (+1080 m/s). Now one stack, 10 t payload, nose cones. |

### C5 index
| link | status | one line |
|---|---|---|
| [1](findings/C5.md#c5-1) | observed | The exact executor and a scripted helmsman: 8/8 and 64/64 on target. |
| [2](findings/C5.md#c5-2) | scored, 2/6 held | Learned helmsman: 17/24 stable, 1/24 on target. It parks high, because k10 barely separates the band from a 20 km miss. |
| [3](findings/C5.md#c5-3) | scored, 1/4 scorable held (#66); 4/6 (600 epochs) | Δv-to-target reward, 5 seeds: 0/40 on target, 24/40 stable, against k10's 1/40 and 26/40; 600 epochs, 3 seeds: 0/24. Paying up to 8× more for the finishing burn didn't make the policy order it; it stops just below "done". |
| [4](findings/C5.md#c5-4) | scored, 6/6 held | Squared Δv encoding: `dv` 22/40 on target and 37/40 stable (from 0/40, 24/40), k10 14/40 and 40/40. The helmsman never orders "done" now; k10 often reaches the band and burns out of it. Gate 0a not met. |
| [5](findings/C5.md#c5-5) | scored, 6/6 held | 10 decisions instead of 5: 28/40 on target, 38/40 stable (per seed −3 … +4). Seed 1 runs out of the 4000 s window; start 424249 fails in every run. Gate 0a not met (3, 5, 6 of 8). |
| [6](findings/C5.md#c5-6) | scored, 5/9 held | "Done" as its own output: the policy stops again (32/40 episodes), but short of the band: 23/40 on target, 30/40 stable, 5 gained and 10 lost against link 5. 10/40 end decaying (link 5: 2), 7 of them stops at a 68–70 km periapsis, which the reward halves but the stop, following Δv still needed, doesn't separate. The flag stays off. Gate 0a not met (5, 2, 4 of 8). |
| [7](findings/C5.md#c5-7) | scored, 3/3 held | Link 5's policies flown with the exact two-body coast (`--coast kepler`) instead of Verlet steps: the same 28/40 on target (3, 5, 6, 7, 7), all 40 outcomes agree, apsides at most 1.01 km apart. No training. The coast is named as a config from here on. |
| [8](findings/C5.md#c5-8) | scored, 4/5 held | Link 5's setup trained on the exact coast, 5 seeds: 26/40 on target (4, 7, 3, 7, 5) and 35/40 stable, against 28 and 38; P2 (≥ 36 stable) refuted. All 5 misses below stable decay at a 66.8–68.6 km periapsis, 4 of them in seed 3. The Verlet cross-check agrees in 40/40. 13/40 end on "done" (link 5: 1/40). About 20.5 minutes per seed, against ~65. Gate 0a not met (4, 7, 3 of 8). Whether it stands as the control is the owner's call. |
| [9](findings/C5.md#c5-9) | scored, 3/5 held | Option (b): link 8's setup on seeds 6–8, trained on each coast. Over 8 seeds, the exact coast gives 38/64 on target and 53/64 stable, Verlet 42/64 and 55/64: −0.50 and −0.25 per seed, within 1 SE, so reseeding. Link 8 stands as the control on seeds 1–8 (on-target sd 2.05). P2 and P3 (stable ≥ 20/24) refuted on both coasts, mostly seed 8 (stable 4 and 3 of 8). 1 of 24 outcomes differs under Verlet. Seeds 6–8 don't bear on Gate 0a. |
| [10](findings/C5.md#c5-10) | scored, 5/8 held | σ annealed from 0.05 to 0.01, trained on the exact coast, 8 seeds: 52/64 on target (6–7 per seed) and 62/64 stable, against link 9's 38/64 and 53/64; 2 decays against 11. By the rule fixed before the runs, Δ = +14 is inconclusive (T = 16.4); the rule sat near the ceiling, since start 424249 is never on target. Gate 0a's bar is met on seeds 1–3 (7, 6, 7 of 8) under both coasts, all 8 seeds ≥ 6/8; learned helmsman over the exact executor, no pilot. The Verlet cross-check agrees in 64/64. Tagging is the integrator's call. |
| [11](findings/C5.md#c5-11) | scored, 6/9 held (one without weight) | A diagnosis of start 424249, no training. It starts at a 118.4 × 64.6 km decaying orbit; the scripted helmsman flies it on target in 2 burns (44.4 m/s). Link 10's policies (seeds 1–3, σ 0) never order a retrograde burn, on any start: about 1,000 orders each on 200 training starts all point 1–80° from prograde, radially out (seeds 1–3; the reviewing session's rollout finds no retrograde order in all 8 seeds, but seeds 4, 5, 7 and 8 order radially in, down to −41°). The starts needing one large retrograde burn (apoapsis ≥ 105 km, 4.2 % of training draws) are on target 0/64. Forcing the retrograde burn first, all three finish on target. The reward pays more for trying it than for stopping except at σ 0.05 from a 71 km periapsis, and the belt (w ≤ 5 km) doesn't lift that case. |
| [12](findings/C5.md#c5-12) | scored, 8/12 held | The burn direction as a 2-vector (`--direction-encoding vector`), link 10's arm otherwise, trained on the exact coast, 8 seeds: Gate 0a 51/64 on target against 52/64, not meaningful; seed 8 drops to 3/8, settling at 80 km. On 64 fixed starts needing a retrograde burn (apoapsis ≥ 105 km): 98/512 against 0/512, from seeds 1, 5 and 8 only (55, 10, 33), inconclusive. 424249 is on target in seeds 1, 5 and 8, the first time. 5 of 8 seeds order retrograde, 3 never do. By the fixed rule the choice is the owner's. The tripwire as written (Gate 0a) is quiet, but the `verlet`-trained audit seed 4 puts all 64 class starts on target against its `kepler` twin's 0: seed spread or training coast, open, one pair. Gate 0a's bar is met on seeds 1–3 (8, 7, 6) under both coasts. |
| [13](findings/C5.md#c5-13) | scored, 5/5 held | Link 12's open question: the direction arm trained on `verlet` for seeds 2, 6 and 7, which reached 0/64 of the apoapsis ≥ 105 km class on `kepler`. 1 of 3 reaches it (24/64), so by the rule fixed before the runs it is seed spread, and the next arm stays on `kepler`. In sum the `verlet` runs do better, in 3 of 4 pairs (with the audit, 161 against 15 of 384 on the needs-lowering starts), but seeds 2, 6 and 7 were picked as `kepler` failures; the one unselected pair, the audit seed 4, is 64/64 against 0 on the class, a single data point. The same `kepler` weights fly alike on both coasts (4 differ in 2,688 episodes), so any `verlet` effect would come through training. Twins of the `kepler` successes would test it without the selection. |
| [14](findings/C5.md#c5-14) | scored, 5/5 and 3/4 held | The direction arm trained on `verlet` for all 8 seeds, against the same 8 on `kepler`: needs lowering 246 against 172 of 768, not meaningful by #100's rule; the class 120 against 98, not meaningful; Gate 0a 58 against 51, inconclusive. Of the `kepler` seeds that reached the class, 1 of 3 still does on `verlet` (seed 1 falls from 55 to 0). Both rules read `kepler`, so the oversampling arm stays there. Whether a run learns the class follows the training path, not the seed or the coast. |
| [15](findings/C5.md#c5-15) | scored, 5/10 held | The direction arm on `kepler` with a quarter of each epoch's starts drawn from those that need lowering (`--oversample-class 0.25`), 8 seeds: needs lowering 182 against 172 of 768, Gate 0a 53 against 51 of 64, the class 125 against 98 of 512, all not meaningful by #100's rule, so #104's mapping reads the fallback (80/85/90 km); which arm is next is the owner's. Seeds 4 and 8 solve the region (90 and 89 of 96, the class 64 and 61, Gate 0a 8/8 with 424249, alike on `verlet`); the other six order no retrograde burn there. The tripwire is quiet (1 of 1,344 outcomes differs). |
| [16](findings/C5.md#c5-16) | scored, 5/17 held | Named intents with "done" as a sixth choice (`--intents`, #108's branch at `8d9226a`), link 12's arm otherwise, `kepler`, 8 seeds: Gate 0a 16 against 51 of 64, meaningfully negative, so by the rule it costs; needs lowering 45 against 172 of 768, inconclusive, 1 seed of 8 at ≥ 32/96. The choice collapsed to raising the periapsis and "done" by about epoch 30; 61 of 64 Gate 0a episodes end on "done", 45 off target. From all 761 off-target stops (Gate 0a and needs lowering, seeds 1–8), the scripted helmsman flying on reaches the target and gains ≥ 0.13: the stop is learned, not paid for. The tripwire is quiet. |
| [17](findings/C5.md#c5-17) | scored, 10/11 held | Link 16's arm with a logarithmic Δv scale (`--dv-encoding log`, #112's branch at `489fadd`), `kepler`, 8 seeds: Gate 0a 43 against 16 of 64 and early stops 15 against 45, both meaningful, so by the rule it works; needs lowering 319 against 45 of 768, inconclusive, 4 seeds of 8 at ≥ 32/96 (the most of any arm, in context). "Done" stayed at 4–9 % of training decisions at epochs 25–34 (link 16: 43–50 %); early training crashed more (34–55 of 64 at epoch 15). Gate 0a stays below link 15's 53, so Best is unchanged. The tripwire is quiet. |
| [18](findings/C5.md#c5-18) | scored, 6/12 held | Link 16's arm with potential-based shaping (`--shaping potential`, #113's branch at `e72fcc1`, closed unmerged), `kepler`, 8 seeds: Gate 0a 13 against 16 of 64 and early stops 50 against 45, both not meaningful, so by the rule no effect; needs lowering 22 against 45 of 768, not meaningful, 1 seed of 8 reaching the region. "Done" still took 41–49 % of training decisions at epochs 25–34 (link 16: 43–50 %). With link 17, the data fit link 16's reading that the early stop is the bet, not slow credit (one arm each, not a proof). The tripwire is quiet. |
| [19](findings/C5.md#c5-19) | scored, 11/15 held | Link 17's arm with potential-based shaping as well (`--dv-encoding log --shaping potential`, #116's branch at `6474725`, closed unmerged), `kepler`, 8 seeds: Gate 0a 33 against 43 of 64, inconclusive; early stops 24 against 15 and needs lowering 230 against 319 of 768, not meaningful, so by #116's rule inconclusive against L. The owner's interaction I_i = (C_i − L_i) − (S_i − int_i) detects no departure from additivity: early stops and needs lowering additive, Gate 0a inconclusive (mean −0.875, SE 0.67), on one seed set. Seed 6 never learned to fly (26–47 of 64 training crashes at epochs 100–299) and stays in the score. The tripwire is quiet. |
| [20](findings/C5.md#c5-20) | scored, 9/10 held | Gate 0p, step one (#120): a scripted pilot that turns (5°/s cap, wheels 0.348°/s² from the simulator's defaults; turn first, ignite within 1°, radially-up start, the owner's choices) flies the scripted helmsman's orders on Gate 0a's evaluation 8/8 on target, Δv 1423.6 against the exact executor's 1295.7 (+9.9 %), median 75.1 against 74.2, decisions 27 against 23; 8 episodes, deterministic. Nearly all of it is the first burn's 27.5–32.3 s wait for the turn; later orders ignite on time. X = 17 % (every episode on target on both sides, the owner's form), set by 424242 alone (+16.3 %; the next +11.0 %). |
| [21](findings/C5.md#c5-21) | scored, 4/10 held | Gate 0p, step two (#124, `a09115a`): a learned pilot that acts every 0.5 s from the order's point (rate and throttle, owning ignition; the lead turn scripted), trained 300 epochs on a per-order correction score, 8 seeds, flown by its mean action under the scripted helmsman on Gate 0a's evaluation: 5, 5 and 8 of 8 on target on the gate seeds 1–3, and 0, 0 and 5 of 8 within 17 %. Gate 0p not met; no seed of 8 passes, and each has an episode at +78 to +82 %. Development (64 seeds): 31–61 on target, only seed 3 below turn-first's Δv, none below the 30° script's. It never holds the throttle at zero while it turns, so small first orders are spent at about 90° off. Large ones are about level with turn-first, and later orders are within about 0.6 m/s. |
| [22](findings/C5.md#c5-22) | scored, 10/14 held | Gate 0p, step three (#126, `8c9f284`): link 21's learned pilot with one change, the lower half of its throttle output mapped to engine off (throttle 100·clip(2u1 − 1, 0, 1)), 8 seeds, flown by its mean action under the scripted helmsman on Gate 0a's evaluation: 7, 8 and 8 of 8 on target on the gate seeds 1–3, and 7, 7 and 7 within 17 %. Gate 0p not met: seed 1 passes (424242 crashed, reported apart), and seeds 2 and 3 fail on 424249 alone (+42.6 %, +77.5 %). Of 8 seeds, 1 and 5 pass. Better than link 21 on the gate's within-17 % counts (U = 64 of 64) and on development Δv (U = 59). Development (64 seeds): 52–64 on target, 6 seeds below turn-first's Δv, none below the 30° script's. On 424249 the excess falls with the wait before ignition, from +59 to +78 % at 0 s to +2.8 % at 16 s. Seed 5 waits longest and runs large development orders out of the 120 s limit (all 7 of its crashes). |
| [23](findings/C5.md#c5-23) | scored, 7/14 held | Gate 0p, step four (#128, `919b0a4`): link 22's pilot with one change, the order's size in the observation on the helmsman's log scale, ln(1 + order) / ln(1001), in place of order / 1000; 8 seeds, flown by its mean action under the scripted helmsman on Gate 0a's evaluation: 8, 5 and 5 of 8 on target on the gate seeds 1–3, and 7, 4 and 4 within 17 %. Gate 0p not met; no seed of 8 passes (link 22: seeds 1 and 5). Against link 22, inconclusive on both tests, leaning worse (U = 16 and 20; within 17 %, 45 against 56). Two families: seeds 1, 5, 6 and 7 fly the gate 8/8 and development 64/64 (seed 7's 15501 m/s is the lowest learned total so far, 62 above the 30° script). In seeds 2, 3, 4 and 8, the large first burns leave the periapsis at −24 to 33 km (others 43–61). Every such crash at the gate passes through #109's early `coast_to` return, but re-flown with a coast that lacks it, all 11 still crash or decay: the first burn is the cause, #109 a side issue. The per-order score prices those burns at only −0.12 to −0.31. 424249's median wait is unchanged at 8 s. |

## Lessons
| lesson | from | one line |
|---|---|---|
| [L1](findings/C1.md#l1) | C1 | The reward drives the curriculum and σ, so a reward comparison is not one variable. |
| [L2](findings/C1.md#l2) | C1, C5 | A wide reward is found but doesn't separate; a narrow one separates but isn't found from far. Near 70 km, no width separates. Promoted to a rule in CLAUDE.md, Results (#70). |
| [L3](findings/C2.md#l3) | C2 | Controller fixes come from sweeping dt and starting states; the sweeps belong in the tests. |
| [L4](findings/C3.md#l4) | C3 | "Can RL do it cheaper?" needs a scripted bar in the same simulator and a reward that values the saving. |
| [L5](findings/C4.md#l5) | C4 | A review script imports the installed package: check `ksp_sim.__file__`. |
| [L6](findings/C4.md#l6) | C4 | GitHub's closing keywords work inside sentences ("does not close #16" closed it). |
| [L7](findings/C4.md#l7) | C4 | `MPLBACKEND=Agg` hides backend bugs. |
| [L8](findings/C4.md#l8) | C4 | Predictions get scored, failed ones included. |
| [L9](findings/C2.md#l9) | C2 | A bookkeeping quantity is checked against a physical one before it becomes a bar. |
| [L10](findings/C3.md#l10) | C3 | A ported model is checked part by part against the real craft. |
| [L11](findings/C1.md#l11) | C1 | A reward reaches only the decisions within ~1/(1 − γ) steps of it. Put it where the decision is made. |

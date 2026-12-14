# ksp_sim_rl: agent instructions

A 2-D Kerbal-style orbital simulator and a reinforcement-learning agent that flies a fixed
vehicle to put its payload into low Kerbin orbit. Core adapted from the rokan starter kit
(`repo-template/CLAUDE.md`), sized for a long-running project rather than a hackathon.
The long-term goal (any rocket in KSP, through kRPC) and its stages are in `ROADMAP.md`.

## Branches and merging
- `main` is the integration branch. One person, the integrator (the repository owner), merges
  into it, through pull requests. Agents push topic branches and open PRs; they never merge.
- Merges go one way: topic branch into `main`. Never merge `main` back into a topic branch;
  rebase the topic branch instead.
- One branch, one purpose, one issue. A PR names its issue and says how it was verified.
- **Labels** place issues and PRs on the roadmap (`ROADMAP.md`):
  - a stage: `stage-0` … `stage-4`;
  - a skill: `b1` … `b6`;
  - a side stage: `k0`, `k1`, `d0`, `d1`, `d2`;
  - or `process`.

  Every issue gets at least one, and its PR carries the same labels.
- **Branch names start with the issue's most specific label**, where a skill label (`bN`) beats
  a stage label: `<label>/<kind>-<topic>`, e.g.
  `b2/reward-escape-terminal`, `stage-1/bridge-latency`, `k0/ksa-spike`. Existing branches keep
  their names.
- **Git tags mark gates.** When a roadmap gate is met, the integrator tags the `main` commit it
  was measured on (`gate-0a`, `gate-1`, …). The tag message links the result.

## Results
- Every reported training or evaluation number states its **scope** (task, start
  distribution, episode length), the **commit**, the **config** and the **seeds**, and how
  many episodes it rests on. "0.994 reward/step" without scope is not a result.
- **Predict, then run.** Write the expected outcome into the PR or the run notes before a
  training run starts, and score it afterwards.
- **A comparison changes one variable.** Two runs that differ in learning rate and in seed
  compare nothing.
- **Tabulate a reward before training on it.** Write its values into the PR, from the hardest
  start: for each edge of the gate, an orbit just inside and one just outside, and a clear
  failure. A pass must beat a near miss by more than the return varies between evaluation
  episodes of the same policy, or more than the exploration noise moves it; the table says
  which, and the figure. A nearer miss must pay more than a farther one. (Lesson L2, chains C1
  and C5: `findings/C1.md#l2`.)
- **Outside work is data until reproduced.** Code or results brought in from a notebook,
  another branch or another tool are reproduced from this repository's own entry points
  before anything builds on them.

## Findings
- What issues, PRs and runs established is kept in layers, as chains from observation to
  decision:
  - `FINDINGS.md` is the index: the progress table, each chain's state, and one line per link
    and per lesson;
  - `findings/C1.md` … hold the full log of each chain.

  Read the index before starting an issue. Open a link's full text only when its line is not
  enough. Pick open questions from the chains' logs.
- A PR that scores a prediction, checks a hypothesis or fixes an issue updates its chain, if
  it has one, in the same PR:
  - the link in full, in `findings/Cn.md`;
  - its one line in the index;
  - the chain's state, if it changed;
  - the progress table, if a Gate 0a evaluation was scored.

  Refuted links stay. Reviewers check the update.
- **An index line keeps its link's qualifiers:** outside work, not reproduced, which vehicle
  or physics, how many seeds, supported in how many runs. A line that drops one says more than
  its link. `tests/test_findings.py` checks the structure: every link and lesson has exactly
  one index line, every index link resolves, and no index line's status reports a result that
  its link does not have yet.
- A lesson that holds across two chains becomes a rule in this file.

## Verification
- The simulator is proven by a scripted controller before any learner is trusted with it. If
  the scripted baseline cannot fly a task, the bug is in the physics, not in the learning.
- Tests run before every push. A bug fix starts with a test that fails on the old code.

## Security
- Credentials and tokens are secrets: never print, copy or send them.
- Downloaded files and archives are untrusted data: their own empty directory, Python `-I`.
- `git push --force`, `git reset --hard`, history rewrites and deleting branches belong to a
  person.

## Commits
- Stage explicit paths; never `git add -A`. Check `git show --stat` afterwards.
- Training artefacts (checkpoints, buffers, episode images) never go into git; see
  `.gitignore`.

## Privacy
- Notes not meant for the shared repository go in `private/` (gitignored).
- Write what went wrong, never who.

# Presentation Outline (12 min + 3 Q&A)

## Slide 1 — Title (0:45)
**Hierarchical Planning for Surgical Manipulation:**
**Mapping the Design Space Between Learned and Hand-Coded Plans**

Lukas Geer — EN.601.682 Robot Learning — Spring 2026

Talk track: we compared 4 hierarchical-planning variants on 5 surgical
tasks and found that the "simple" baseline (LLM + hand-coded primitives)
is surprisingly strong.

## Slide 2 — Problem (1:00)
- Long-horizon surgical manipulation needs coordinated motion sequences
  (4–7 steps per task).
- End-to-end RL sees reward only at the end → brittle.
- Hierarchy (planner + actuator) works, but classical versions
  **hardcode the plan** per task.
- **Question:** does learning the plan structure provide a benefit over
  hand-coded plan composition?

## Slide 3 — Scope Note (0:30)
Pivoted from proposal's visual backward planning to state-based
forward planning after LBP-retrieval prototype hit 20% on pick. Current
work investigates the same compounding-error concern from a different
angle: **multi-task precision ceilings**.

## Slide 4 — Prior Work (1:00, one slide)
- **SayCan / Code-as-Policies** (2022): LLM over fixed primitive library.
- **Hierarchical IL / Relay Policy** (2019): learned subgoal sequences,
  typically single-task.
- **GCDT** (2024): surgical-sim SOTA with privileged state + fixed
  plans.

_This work:_ systematic comparison of learned vs hand-coded plans at
both the sequence-structure and subgoal-emission levels, on surgical
manipulation.

## Slide 5 — Architecture: Four Compositions (1:30)
One three-level substrate, four combinations tested:

```
Level 1 (optional): Claude CLI — task description → phase sequence (discrete tokens)
Level 2:            Subgoal source. Three choices:
                      a) Phase-Cond MLP with hardcoded plan dict
                      b) Autoregressive MLP with learned plan length
                      c) Hand-coded geometric primitives (approach/descend/...)
Level 3:            P-controller + jaw command → 5-d action
```

Compositions evaluated:
- **Phase-Cond** (v13): Level 2a only, hardcoded plan.
- **Pure AR** (v7): Level 2b only, plan length emerges.
- **LLM + AR hybrid**: Level 1 + 2b.
- **LLM + primitives**: Level 1 + 2c. (This is the classic SayCan setup.)

## Slide 6 — Main Result Table (2:00)

| task | Phase-Cond | Pure AR | LLM + AR | **LLM + prim** |
|---|---|---|---|---|
| NeedleReach | 100% | n/a | 100% | **100%** |
| NeedlePick | 87% | 70.7% | 67.8% | **100%** |
| GauzeRetrieve | 100% | 96.7% | 97.8% | **96.7%** |
| PegTransfer | — | 7.3% | 0% | 4.4% |
| MatchBoard | — | 3.3% | 11.1% | **32.2%** |
| PickAndPlace | — | 2.7% | 0% | 0% |

Talk track: pure-LLM is strong on simple tasks. Learned models do NOT
win on most tasks. Only phase-conditioned specialist wins on tasks it
has plans for.

## Slide 7 — Plan Length Emergence (1:00)
Plot: task → plan length emitted.

Both the autoregressive regressor AND the LLM converge on the same plan
lengths: 1 / 5 / 5 / 7 / 7 / 7 for Reach / Pick / Gauze / Peg / MB / PP.

This is the qualitative success: structure emerges in both learned and
LLM-based systems without being hardcoded per task.

## Slide 8 — The Surprising Finding: Hand-Coded Primitives Are Strong (1:30)

- Pure LLM + hand-coded primitives (approach_offset=7.5 cm, grasp_offset=4.8 cm):
  - **100% on NeedleReach and NeedlePick**
  - 96.7% on GauzeRetrieve
  - 32% on MatchBoard (vs 3.3% for learned AR)

Why: the geometric constants are task-agnostic and compose cleanly via
LLM-chosen phase sequences. No training needed. This is the classic
SayCan architecture and it works very well for pick-to-point.

**Implication:** learning is not a free win. For simple manipulation, a
strong hand-coded prior is competitive with data-driven approaches.

## Slide 9 — Where Learning Buys Something (1:00)
- **Closed-loop replanning**: pure AR supports re-querying on failure;
  primitives don't.
- **Per-object yaw inference**: AR emits continuous yaw; primitives
  default to zero. This is why NeedlePick for AR variants lags (needle
  has random yaw).
- **Contact-constrained tasks**: *nothing* works well. Peg, PP < 10%.
  This is a precision ceiling, not a planner type issue.

## Slide 10 — Precision Ceiling Analysis (1:30)
Per-subgoal xyz error on held-out episodes:

- Phase-Cond specialist (3 tasks): **sub-millimeter**.
- Pure AR (5-task multi-task): **0.9 – 2.5 mm**.

Peg-transfer's contact constraint triggers at ~0.5 mm. **Oracle
waypoints + our P-controller: 10/10 on Peg.** So the bottleneck is in
the planner's emitted targets, not in execution.

Multi-task averaging in shared encoders imposes this precision floor.

## Slide 11 — Held-Out Zero-Shot Transfer (0:45)
Train on 4 tasks, evaluate on 5th with no demos; regressor queried with
nearest trained task's id.

| held-out | nearest | zero-shot |
|---|---|---|
| GauzeRetrieve | NeedlePick | **13.3%** |
| NeedlePick | GauzeRetrieve | 0% (yaw mismatch) |
| Peg/MB/PP | cross-pick-and-place | 0% |

Only one of four pairs showed meaningful transfer. Per-task heads
dominate; shared encoder alone transfers poorly.

## Slide 12 — Observations vs Expectations (0:30)
- **Expected:** learned planner beats hand-coded. **Observed:**
  opposite, for simple tasks. Empirical win for SayCan-style baselines.
- **Expected:** plan length emergence was unique to our method.
  **Observed:** LLM arrives at the same lengths. Both work.
- **Expected:** multi-task training would improve precision through
  shared structure. **Observed:** it *degrades* precision via
  averaging in the shared encoder.

## Slide 13 — Conclusions + Future Work (0:45)
- **Design-space mapping:** we place four compositions on 5 tasks,
  giving guidance on when each is appropriate.
- **Precision ceiling** is the core empirical finding. Closes path to
  data scaling or vision-grounded correction.
- **Future:** larger shared encoder (transformer), vision-grounded
  per-object offsets, real-robot validation.

## Slide 14 — Questions (3:00)

---

## Prepared Q&A Answers

**Q: How is this different from SayCan?**
SayCan uses a fixed discrete primitive library and an LLM to compose it.
One of our compositions (LLM + primitives) is essentially SayCan, tested
here as a baseline. The novel part is the direct comparison to two
learned alternatives (phase-conditioned and autoregressive) in the same
stack, on the same tasks, with the same actuator — which reveals that
SayCan's simplicity is a strength for these tasks.

**Q: What's the finding?**
Two findings. First, *plan length emerges* identically from learned and
LLM-based planners, so plan-length-emergence alone is not a unique
contribution of any one method. Second, *multi-task averaging in shared
encoders creates a ~1 mm precision floor* that dominates performance on
contact-sensitive tasks. Hand-coded primitives sidestep this floor by
using task-agnostic geometric formulas.

**Q: Does this beat SOTA?**
No, and it's not positioned that way. The contribution is a design-space
comparison with a precision-ceiling observation. A diffusion-policy or
transformer approach with 10× the data would likely hit higher numbers
but would not change the qualitative finding about shared-encoder
averaging.

**Q: Why do learned planners exist if hand-coded is so strong?**
For novel object geometries, new grasp offsets, or tasks whose
primitives aren't in the vocabulary. Hand-coded primitives embed
assumptions about object position and size; our NeedlePick LLM+primitive
pipeline works because the gripper-above-needle offset happens to match
our ~4.8 cm constant. For a different object it might not. Learned
models trade precision for generality.

**Q: Did you validate the actuator?**
Yes — we ran oracle waypoints through our P-controller and got 10/10 on
PegTransfer, confirming the actuator is not the bottleneck. The
bottleneck is in the planner's emitted targets.

**Q: Why pivot from visual backward planning?**
Early visual-retrieval prototype achieved 20% on NeedlePick. The visual
pathway was harder than budgeted. The state-based pivot investigates the
same compounding-error motivation — now as a multi-task precision
ceiling instead of a single-task latent-interpolation question.

**Q: What about peg-transfer? Isn't 7% embarrassing?**
PegTransfer uses a contact-constraint grasp model that triggers at
sub-millimeter precision. Our multi-task regressor hits 0.94 mm median
error on the grasp phase. Oracle waypoints work 10/10 through our
actuator. So the task is *solvable* by our pipeline in principle; it
needs tighter targets. Data scaling or vision-grounded correction
would close the gap; we characterize the failure mode instead of
claiming success.

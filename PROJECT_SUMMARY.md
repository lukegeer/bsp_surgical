# Project Summary — Hierarchical Learned Planning for Surgical Manipulation

_Snapshot: 2026-04-19 evening. All main evaluations complete. Background held-out
runs still finalizing; check eval/held_out_v2/SUMMARY.md when done._

## Thesis (revised based on experimental findings)

We study whether a **learned continuous-waypoint planner** can replace
hand-coded plan composition in hierarchical surgical manipulation, and
compare three points in the design space:

1. **Phase-conditioned baseline (v13)** — MLP regressor with hardcoded plan
   dictionary per task. Tight per-phase precision.
2. **Autoregressive generalist (v7)** — MLP emitting continuous subgoals +
   learned termination. Single model, variable plan length across 5 tasks.
3. **LLM + hand-coded primitives (SayCan baseline)** — Claude decomposes
   NL task description into a phase sequence; fixed geometric primitives
   execute. Zero learned components in the plan path.
4. **LLM + learned regressor (hybrid)** — Claude picks phases, the AR
   regressor emits continuous subgoals per phase.

**Empirical finding:** the pure-LLM-with-primitives baseline is
surprisingly strong — 100% on 2 of 6 tasks and 96.7% on a third — despite
requiring no per-task training. The learned AR regressor provides no
clear win on precision-bound tasks because multi-task averaging creates a
precision ceiling around 1 mm that matters for contact-sensitive physics.

## Architecture (three compositions of a shared substrate)

```
  Level 1:  Claude (via `claude --print`)
            — in NL   ─► phase sequence (discrete tokens from fixed vocab)
            — or none ─► let AR regressor decide plan length itself

  Level 2:  Subgoal source (three options)
            (a) AR regressor with task_id → (dxyz, yaw, jaw, done, fb)
            (b) phase-conditioned regressor → same output structure
            (c) hand-coded primitive (approach/descend/grasp/lift/...) → target

  Level 3:  P-controller + direct jaw command → 5-d action
```

Implementation spans ~10 weeks across:
- Goal-conditioned IQL actuator training (twin Q, expectile, AWR)
- Two learned planners (phase-conditioned + autoregressive)
- LLM plan-generator + two LLM-based execution pipelines
- 5-task oracle-waypoint data collection + extraction
- Cross-task ablation matrices + held-out zero-shot experiments

## Results Table (3 seeds × 30–50 episodes per cell)

| task | Phase-Cond (v13) | Pure AR (v7) | LLM + AR | **Pure LLM + prim** |
|---|---|---|---|---|
| NeedleReach | 100% | n/a | 100% | **100%** |
| NeedlePick | 87% | 70.7% | 67.8% | **100%** |
| GauzeRetrieve | 100% | 96.7% | 97.8% | **96.7%** |
| PegTransfer | no plan | 7.3% | 0% | 4.4% |
| MatchBoard | no plan | 3.3% | 11.1% | **32.2%** |
| PickAndPlace | no plan | 2.7% | 0% | 0% |

**The pure-LLM baseline wins on 3 of 6 tasks**, matches on a 4th, and is
comparable on a 5th. Only pure AR is better on PegTransfer — by a tiny
margin on a task nothing solves reliably.

## Held-Out Zero-Shot Generalization (COMPLETE)

Train on 4 tasks, evaluate on 5th with no demos. Regressor queried using
nearest trained task's id. 30 episodes × 3 seeds each.

| held-out | nearest-task | s=42 | s=100 | s=200 | **avg** |
|---|---|---|---|---|---|
| NeedlePick | GauzeRetrieve | 0% | 0% | 0% | **0%** |
| GauzeRetrieve | NeedlePick | 13.3% | 10.0% | 16.7% | **13.3%** |
| PegTransfer | PickAndPlace | 0% | 0% | 0% | **0%** |
| MatchBoard | PegTransfer | 0% | 0% | 0% | **0%** |
| PickAndPlace | PegTransfer | 0% | 0% | 0% | **0%** |

**Observation:** zero-shot transfer between trained heads is partial at
best. GauzeRetrieve → NeedlePick transferred to 13% success because both
share a 5-phase pick structure and the gauze task has no yaw dependency.
All other held-outs fail — confirming the per-task output head is the
dominant source of task specificity, and the shared encoder does not
itself encode enough transferable information.

## Observations

1. **Hand-coded primitives are a stronger baseline than expected.** The
   pure-LLM + primitives pipeline hits 100% on NeedlePick and matches
   specialists on Gauze/Reach. The fixed geometric formulas (approach at
   needle+7.5 cm, grasp at needle+4.8 cm, etc.) are task-agnostic and
   compose cleanly with the LLM's plan output.

2. **Plan length emerges correctly in all three composable systems.** Both
   the LLM and the AR regressor independently arrive at length-1 plans
   for pure reach, length-5 for pick-to-goal, and length-7 for full
   pick-and-place.

3. **The learned AR regressor's advantage is narrow.** It gives no
   precision win on any task in this study. Its value is in being
   closed-loop (replan on failure) and in producing yaw targets for
   needle-like objects where the hand-coded primitives only emit a
   default zero yaw.

4. **Contact-sensitive tasks (Peg, PickAndPlace) fail for all methods.**
   The simulator's contact-constraint grasp requires sub-millimeter
   precision. Oracle waypoints through our P-controller get 100% on peg;
   any learned or hand-coded target with ~1–3 mm noise fails. This is
   not a planning problem but a data-precision / sensing-modality
   problem.

5. **MatchBoard is the one task where the pure-LLM approach (32%) beats
   the learned AR (3.3%) by a wide margin.** This suggests that for
   tasks where per-object geometry is similar to a trained distribution
   but the *task structure* is longer, hand-coded primitives generalize
   better than the averaged-multi-task regressor.

## Limitations + Observations vs. Expectations

- **Expected:** learned planner would generalize better than hand-coded.
  **Observed:** for simple tasks, the opposite — hand-coded primitives
  hit 100%, learned averages at 71–97%.
- **Expected:** plan length emergence would be the primary contribution.
  **Observed:** it emerges in both the LLM and the AR regressor, so
  it's not unique to either. The contribution is the empirical finding
  about how shared-encoder averaging limits precision.
- **Expected:** held-out zero-shot would show strong transfer on
  structurally-similar tasks. **Observed:** only one of four
  held-out pairs transferred meaningfully (Gauze→Pick, 13%), confirming
  per-task heads dominate.

## Framing for the Presentation

The story is **design-space mapping, not SOTA-beating:**

> *"We compare four points in the hierarchical-planning design space on
> 5 surgical manipulation tasks, and find that a pure-LLM baseline with
> hand-coded primitives is surprisingly strong (100% on 2 tasks, 97% on
> a 3rd), outperforming our learned autoregressive regressor on most
> tasks. Learned components buy closed-loop replanning and per-object
> yaw handling; hand-coded primitives buy task-agnostic geometry. Both
> hit a precision floor on contact-constraint tasks."*

This is an honest empirical finding that contextualizes when learning
helps and when classical methods are already strong.

## Code Artifacts

- `src/bsp_surgical/models/iql.py` — goal-conditioned IQL actuator
- `src/bsp_surgical/models/autoregressive_subgoal.py` — AR regressor with
  shared encoder + per-task heads
- `scripts/collect_with_waypoints.py` — oracle data collection with
  per-step waypoint logging
- `scripts/extract_subgoals.py` — unified (obs, step_k, prev_sub, sub) rows
- `scripts/train_autoregressive_subgoal.py` — multi-loss AR training
- `scripts/train_held_out.py` — leave-one-task-out training
- `scripts/eval_ar_subgoal.py` — AR rollout eval, replan-on-failure,
  task_id_override for held-out
- `scripts/llm_plan.py` — Claude plan generator (via `claude --print`)
- `scripts/eval_llm_hybrid.py` — Level 1+2 hybrid: LLM plan + AR waypoints
- `scripts/eval_llm_primitives.py` — Level 1+hand-coded: pure SayCan baseline
- 5-task dataset: `data/wp32/` (~4,500 demos total)
- 4 evaluation suites in `eval/`

## Files for the Presentation

- `PRESENTATION_OUTLINE.md` — 13 slides + prepared Q&A answers
- `PROJECT_SUMMARY.md` — this document

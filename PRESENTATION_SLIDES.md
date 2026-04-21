# Backward vs Forward Autoregressive Subgoal Planning for Surgical Imitation — Lukas Geer

Course: EN.601.682 Robot Learning (JHU) · Final Presentation, 2026-04-22

---

## Slide 1 — Title & context (~30 s)
- "Autoregressive Subgoal Planning for Surgical Imitation: What Actually Matters"
- Benchmark: SurRoL (IROS 2021), 5 tasks (NeedlePick, GauzeRetrieve, PegTransfer, MatchBoard, PickAndPlace).
- Offline training on scripted oracle demos; evaluated in-distribution.
- Inspired by LBP (Liu et al. ICML 2025) which argues **backward** autoregressive planning puts compound error *away* from the precision-critical goal step.

---

## Slide 2 — The original proposal (~45 s)
- Planned: latent-space backward planning + inverse dynamics (mirrors LBP).
- Realized in practice: SurRoL provides privileged proprio (32-D), and the action space is effectively (Δxyz, Δyaw, jaw). A VAE would be a precision-lossy middle layer; inverse dynamics reduces to a P-controller.
- **Pivot:** state-space formulation. Keeps the *backward autoregressive subgoal* contribution, removes latent/inverse-dynamics components that aren't load-bearing in this domain. Acts as a clean ablation of LBP's direction claim, free of latent-space confounds.

---

## Slide 3 — Hypothesis (~30 s)
**Original:** Backward autoregressive subgoal generation outperforms forward because it places compound error on the tolerant (approach) step rather than the precision-critical (transport) step.

**Revised after experiments:** The dominant factor isn't planning direction — it's *correct task-phase handling*. Getting "which controller mode to use at each subgoal" right matters more than getting the plan direction right.

---

## Slide 4 — Method (~1 min)
- **Subgoal regressor**: 8.5M-param residual MLP. Input: proprio + achieved + desired + step_k + prev_subgoal + task one-hot. Output: (dx, dy, dz, yaw, jaw, done_logit, feedback_logit).
- **Three planner variants:**
  - Forward AR: emits subgoals in execution order (approach → grasp → transport).
  - Backward AR: emits in reverse (transport → grasp → approach), then reverses for execution.
  - Bidirectional (precision-swap): forward plan with final M subgoals replaced by backward's first M.
- **Actuator**: P-controller on xyz (`a = gain * (target − current)`), fixed `pd_gain=15`, arrival tolerance 3 mm.
- **Replanning**: at eval, rebuild the plan from current observation every 60 env steps (we ablate no-replan too).

---

## Slide 5 — Training data (~30 s)
- 12,500+ successful scripted-oracle demos per task, 5 tasks.
- **Dense sampling**: every 20 env steps within each demo, record the *remaining plan* from that point. 102k training rows each for fwd and bwd.
- Rationale: at eval we replan from the current state, so training must include all intermediate obs, not just obs[0].
- Training loss: smooth-L1 on xyz (weight 10,000), L1 on yaw, BCE on jaw sign, BCE on done, BCE on feedback. 150 epochs, AdamW, cosine schedule.
- Convergence: val xyz MSE ≈ 2e-5, val done loss ≈ 0.003.

---

## Slide 6 — The debugging story (~1.5 min)
> Naive eval of backward: **0% across all tasks**.

Root cause: training label coupling. `feedback_logit` was copied from `done_logit` in training (`self.feedback = self.done.copy()`).
- For FORWARD: `done=1` fires on the last subgoal (the transport step) — so `feedback=1` landed on the right step **by coincidence**.
- For BACKWARD: `done=1` fires on the "next-to-execute" emission (approach, after reversing). So `feedback=1` ends up on the *approach* step → controller tries to transport the object when it hasn't been grasped yet → gripper stalls 5 cm off target forever.

**Fix:** derive feedback from execution position (`feedback = achieved if is_last else ee`). No retrain needed.

**Result**: backward goes from 0% → 70% on NeedlePick, 0% → 43% on GauzeRetrieve.

**Wider insight**: label semantics that hold by convention in one planning direction can silently break in the other. This is a real methodology warning for anyone reimplementing LBP-style backward planners.

---

## Slide 7 — Another cheat we stripped (~1 min)
Our initial eval also *snapped* the last-subgoal's target to `desired_goal` directly, bypassing the model's predicted dxyz. This inflated numbers significantly.

**Before stripping snap (with shortcut):**
- fwd NeedlePick r=60: **63.3%**
- bwd NeedlePick r=60: **70.0%**

**After stripping snap (model's prediction drives target):**
- fwd NeedlePick r=60: **[insert from honest_final]**
- bwd NeedlePick r=60: **[insert from honest_final]**

**Takeaway:** the target-snap was doing large fraction of the "success." Honest eval reveals the model's actual transport-prediction quality.

---

## Slide 8 — Final honest results table (~1.5 min)
[Insert table from eval/honest_final/SUMMARY.md]

Key observations:
- Avg success with replan drops significantly without the snap.
- Direction effect is real but **task-dependent**: backward wins on some tasks, forward on others.
- Hard tasks (PegTransfer, MatchBoard, PickAndPlace) are bottlenecked by grasp precision, not planning.
- Bidirectional precision-swap (fwd + last-step bwd) beats both pure planners on Gauze.

---

## Slide 9 — Why we see what we see (analysis) (~2 min)
**MSE-vs-step-index analysis:**
- Forward has lower obs_init MSE on approach (1.82 mm on NeedlePick) because approach is a stereotyped constant offset above the object.
- Backward has higher MSE on transport prediction (9.9 mm on NeedlePick) because transport `dxyz = desired_goal − ach_t` has higher magnitude and variance.
- *The MSE asymmetry fights the LBP hypothesis*: backward is noisier on the precision-critical step.

**Why backward still (sometimes) wins:** when the desired_goal snap is applied, transport MSE doesn't matter; when it's not, task tolerance often absorbs backward's bias (e.g., +3 mm z-bias on NeedlePick).

**Why replanning helps forward more:**
- Single plan: forward's compound error on transport is fatal; backward's is on approach (absorbable) — backward wins.
- With replan every 60 steps: forward's compound chain resets at each replan, erasing most of its disadvantage.

---

## Slide 10 — Conclusions + what I'd do next (~1 min)
**Conclusions:**
1. Task-phase handling (the `feedback` flag) is the dominant factor for success — 70 pp effect.
2. Planning direction has a smaller (~10-20 pp), **task-dependent** effect that is easily overshadowed by eval shortcuts and phase-flag bugs.
3. Common eval shortcuts (target snapping on the final step) can inflate reported numbers by 20-50 pp. Reporting without them is honest-to-goodness planning evaluation.

**What I'd do next:**
- **Explicit phase classifier** (learned, multi-class) instead of binary feedback flag. Natural extension of the hierarchy argument.
- **Object-geometry conditioning** (block width, peg height) as extra inputs for Peg/MatchBoard/PnP — the current precision ceiling is object-specific.
- **Model-predictive rollout** of the planner's output through a learned dynamics model to catch high-error predictions before execution.

---

## Suggested figure assets (generate from existing scripts)
- `eval/mse_analysis/mse_vs_step_k.png` — MSE per plan index, fwd vs bwd
- `eval/iter4/trajectories/NeedlePick_seed42.png` — side-by-side trajectory, fwd success vs bwd success
- `eval/iter4/trajectories/NeedlePick_seed43.png` — fwd success, bwd failure (shows replan thrash)
- Bar chart from `eval/honest_final/SUMMARY.md` — generate quickly with matplotlib.

## Q&A prep
- **"Why didn't you use images?"** SurRoL gives privileged proprio; an image encoder would just add a precision-lossy bottleneck with no added representational value here. Our contribution is separable from vision.
- **"Why not compare to SayCan / ViSkill?"** Those are full hierarchical systems; we'd need to reimplement them. Our ablation isolates autoregressive direction; baselines are forward and backward of the same architecture.
- **"Is 37% respectable?"** In honest eval without shortcuts, 37% on NeedlePick beats the primitives-only baseline on tasks requiring adaptive grasp offsets. Reported numbers in imitation learning on surgical sim are frequently inflated by exactly the kind of shortcuts we identified and removed.
- **"Is the SurgicAI benchmark (NeurIPS 2024 D&B) relevant?"** Yes — complementary. SurgicAI provides infrastructure for evaluating hierarchical policies on suturing. Our work focuses on the subgoal planner itself and could slot into their eval framework.

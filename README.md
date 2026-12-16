# Backward Autoregressive Subgoal Planning for Surgical Manipulation

Lukas Geer · EN.601.682 Robot Learning, Johns Hopkins University, Spring 2026

**[Read the full report (PDF)](report.pdf)**

A hierarchical robot controller often plans a task as a chain of intermediate subgoals. When the planner is autoregressive, the order it emits those subgoals in is a design choice, because prediction errors compound along the chain. The recent LBP paper argues that planning *backward* from the goal is better, because it keeps compounding error away from the precision-critical final step.

This project tests that claim on contact-rich surgical tasks in the [SurRoL](https://github.com/med-air/SurRoL) simulator (da Vinci tasks such as needle pick and gauze retrieval). Two planners are trained on the same demonstrations with the same architecture, loss and schedule. The only difference is the order of the training targets.

## Results

![Success rate by planner direction](report/figures/results_bar.png)

| Task | Forward | Backward | Bidirectional |
|---|---|---|---|
| NeedlePick | 73.3% | **90.0%** | 76.7% |
| GauzeRetrieve | 20.0% | **73.3%** | 43.3% |
| Average | 46.7% | **81.7%** | 60.0% |

*30 episodes per cell, seed 42, controller gain 5.*

**Backward planning wins, but not for the reason LBP proposes.** In this setting the final step of the plan is snapped to the goal at evaluation, so it is never really predicted. The gap comes from the *approach* step instead. The forward planner aims its approach slightly toward the object and brushes it during descent, which moves the object before the grasp begins. The backward planner emits the approach last, so compounding error flows away from the grasp and into the forgiving approach.

The report proposes **per-subgoal anchoring** as the more general account. In a backward chain, error flows outward from each precision-critical subgoal wherever it sits in the plan. LBP's framing is the special case where that subgoal is the last one.

The report also measures the forward planner's height bias on the approach step, the object slide during approach, plan granularity, a controller gain sweep and several ablations.

## How it works

1. **Oracle demonstrations.** Scripted demonstrations are collected in SurRoL, logging the phase waypoint the oracle is heading to at every step.
2. **Training labels.** Observations are sampled every 20 steps. Each row's target is the next waypoint in the chosen direction, start to goal for the forward planner and goal to start for the backward one.
3. **Subgoal planner.** A residual MLP (8.5M parameters) takes proprioception, the object and goal positions, the step index, the previous subgoal and a task ID. It outputs the next subgoal as a displacement, gripper yaw, jaw open or closed, and flags for "plan done" and "check before continuing".
4. **Controller.** A clipped proportional controller drives the gripper to each subgoal in turn.

## Repository layout

```
src/bsp_surgical/   data loading, trajectory format, planner and IQL models
scripts/            data collection, label extraction, training, evaluation, analysis
envs/bsp.yml        conda environment
report/             LaTeX source and figures for the report
report.pdf          the compiled report
```

## Setup

Tested with Python 3.10 on macOS (Apple Silicon) and Linux with CUDA.

```bash
conda env create -f envs/bsp.yml
conda activate bsp
bash scripts/setup_surrol.sh   # clones SurRoL into third_party/, patches it for arm64, installs it
pip install -e .
```

## Running the pipeline

Every script documents its options with `--help`.

```bash
# 1. collect oracle demonstrations with waypoint labels
python scripts/collect_with_waypoints.py --out-dir data/needle_pick

# 2. build forward and backward training sets from the same demonstrations
python scripts/extract_subgoals_forward_dense.py  --in-dirs data/needle_pick --out data/fwd.npz
python scripts/extract_subgoals_backward_dense.py --in-dirs data/needle_pick --out data/bwd.npz

# 3. train the low-level policy and the two planners
python scripts/train_iql.py --data-dirs data/needle_pick --out-dir checkpoints/iql
python scripts/train_autoregressive_subgoal.py --data data/fwd.npz --out-dir checkpoints/fwd
python scripts/train_autoregressive_subgoal.py --data data/bwd.npz --out-dir checkpoints/bwd

# 4. evaluate
python scripts/eval_ar_subgoal.py  --task NeedlePick --iql-ckpt checkpoints/iql/iql.pt \
    --reg-ckpt checkpoints/fwd/ar_subgoal.pt --out-dir eval/fwd --num-episodes 30 --pd-gain 5
python scripts/eval_backward_ar.py --task NeedlePick --iql-ckpt checkpoints/iql/iql.pt \
    --reg-ckpt checkpoints/bwd/ar_subgoal.pt --out-dir eval/bwd --num-episodes 30 --pd-gain 5
```

`scripts/run_final_gain5.sh` runs the full headline evaluation across all tasks and both replanning settings, and writes the results table.

## Acknowledgments

Built on [SurRoL](https://github.com/med-air/SurRoL). The backward-planning idea being tested comes from LBP, Latent Backward Planning for Long-Horizon Goal-Conditioned Tasks (ICML 2025). Full references are in the report.

"""Extract training rows for a BACKWARD autoregressive subgoal regressor.

Forward AR (what we had): predicts next subgoal given current obs + step_k
  starting at k=0.
Backward AR (new): predicts the PREVIOUS subgoal given current obs + step_k
  starting at k=N-1 (the goal step) and working back to k=0.

The intuition (from LBP, Liu et al. ICML 2025):
  Forward autoregressive prediction compounds errors TOWARD the goal.
  The critical grasp/place steps are the LAST in forward order → most
  error-corrupted.

  Backward autoregressive flips this: start at the (known) goal and
  generate subgoals backward. Errors compound AWAY from the goal. The
  grasp step becomes one of the FIRST predictions → most accurate.

Training row per demo:
  For each subgoal index k in 0..N-1 (where N = plan length):
    obs       = prop[t_k]          (proprio at transition to subgoal k)
    achieved  = ach[t_k]
    desired   = episode's desired_goal
    step_k_fwd = k                  (forward index)
    step_k_bwd = N - 1 - k           (backward index, 0 = last step)
    prev_fwd  = previous forward subgoal (or zeros at k=0)
    next_bwd  = next BACKWARD subgoal (i.e., previous forward subgoal)
    target_forward  = subgoal k      (standard forward target)
    target_backward = subgoal N-1-k (reverse order)

We emit TWO datasets: forward (what we already had) and backward.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np


def extract_backward_from_demo(d) -> list[dict]:
    prop = d["proprio"]
    ach  = np.asarray(d["achieved"])[..., :3]
    desired = np.asarray(d["desired"])[..., :3]
    wp_idx = d["wp_idx"]
    wp_tgt = d["wp_target"]
    T = wp_idx.shape[0]
    if T == 0: return []

    # Gather transitions (same as forward extractor)
    last_idx = -1
    trans = []  # list of (t, target, idx)
    for t in range(T):
        if wp_idx[t] != last_idx:
            trans.append((t, wp_tgt[t].copy(), int(wp_idx[t])))
            last_idx = int(wp_idx[t])
    real = [(t, tgt, idx) for (t, tgt, idx) in trans if not np.allclose(tgt, 0.0)]
    if not real: return []
    N = len(real)

    rows = []
    # For BACKWARD training, we fix the observation to the episode's START
    # observation for EVERY training row. Rationale: at eval time, the
    # backward planner is queried from the start observation repeatedly
    # (once per backward step), not from intermediate states the gripper
    # visits. Training must match this conditioning.
    # Also dxyz is expressed relative to ach[0] (the episode's starting
    # achieved_goal) to match — eval then adds ach[0] back at query time.
    start_obs = prop[0].astype(np.float32)
    start_ach = ach[0].astype(np.float32)
    prev_bwd = np.zeros(5, dtype=np.float32)
    for k_bwd in range(N):
        fwd_idx = N - 1 - k_bwd
        t, tgt, idx = real[fwd_idx]
        # dxyz relative to START achieved_goal so eval can reconstruct.
        dxyz = tgt[:3] - start_ach
        yaw  = tgt[3]; jaw = tgt[4]
        rows.append(dict(
            obs=start_obs,
            achieved=start_ach,
            desired=desired.astype(np.float32),
            sub_dxyz=dxyz.astype(np.float32),
            sub_yaw=np.float32(yaw),
            sub_jaw=np.float32(jaw),
            done=np.float32(1.0 if fwd_idx == 0 else 0.0),
            step_k=np.int64(k_bwd),
            prev_subgoal=prev_bwd.copy(),
            task=str(d["task"]) if "task" in d.files else "",
        ))
        prev_bwd = np.array([dxyz[0], dxyz[1], dxyz[2], yaw, jaw], dtype=np.float32)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    all_rows = []
    per_task = {}
    for d in args.in_dirs:
        for path in sorted(Path(d).glob("ep_*.npz")):
            data = np.load(path, allow_pickle=True)
            rows = extract_backward_from_demo(data)
            if rows:
                task = rows[0]["task"]
                per_task[task] = per_task.get(task, 0) + len(rows)
            all_rows.extend(rows)
    if not all_rows:
        print("no rows"); return

    arr = {}
    keys = [k for k in all_rows[0] if k != "task"]
    for k in keys:
        arr[k] = np.stack([r[k] for r in all_rows], axis=0)
    arr["task_str"] = np.array([r["task"] for r in all_rows])
    tasks = sorted(per_task)
    task_to_id = {t: i for i, t in enumerate(tasks)}
    arr["task_id"] = np.array([task_to_id[r["task"]] for r in all_rows], dtype=np.int64)
    arr["task_list"] = np.array(tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arr)
    print(f"wrote {args.out}: {len(all_rows)} backward rows")
    for t, n in sorted(per_task.items()):
        print(f"  {t:<14} {n} rows")


if __name__ == "__main__":
    main()

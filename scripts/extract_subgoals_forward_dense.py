"""Extract FORWARD AR training rows with DENSE obs sampling.

For every timestep t in the demo sampled at stride K, and for each remaining
subgoal j in 0..(N-1-k_t) where k_t is the subgoal active at time t:
  obs       = prop[t]
  achieved  = ach[t]
  desired   = desired_goal
  step_k    = j
  prev_sub  = prior emitted subgoal in this rollout (zeros at j=0)
  target    = subgoal[k_t + j]  (dxyz relative to ach[t])
  done      = (k_t + j == N - 1)

Matches eval behavior with --replan-every-steps: the model has seen obs at
arbitrary in-rollout timesteps, not just at subgoal boundaries.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np


def extract(d, stride: int) -> list[dict]:
    prop = d["proprio"]
    ach  = np.asarray(d["achieved"])[..., :3]
    desired = np.asarray(d["desired"])[..., :3]
    wp_idx = d["wp_idx"]
    wp_tgt = d["wp_target"]
    T = wp_idx.shape[0]
    if T == 0: return []
    last_idx = -1
    trans = []
    for t in range(T):
        if wp_idx[t] != last_idx:
            trans.append((t, wp_tgt[t].copy(), int(wp_idx[t])))
            last_idx = int(wp_idx[t])
    real = [(t, tgt, idx) for (t, tgt, idx) in trans if not np.allclose(tgt, 0.0)]
    if not real: return []
    N = len(real)
    trans_times = [r[0] for r in real]

    rows = []
    task = str(d["task"]) if "task" in d.files else ""

    for t in range(0, T, stride):
        k_t = 0
        while k_t < N and trans_times[k_t] <= t:
            k_t += 1
        if k_t >= N: continue
        obs_t = prop[t].astype(np.float32)
        ach_t = ach[t].astype(np.float32)
        prev_sub = np.zeros(5, dtype=np.float32)
        for j in range(N - k_t):
            _, tgt_j, _ = real[k_t + j]
            dxyz = (tgt_j[:3] - ach_t).astype(np.float32)
            yaw  = np.float32(tgt_j[3])
            jaw  = np.float32(tgt_j[4])
            rows.append(dict(
                obs=obs_t, achieved=ach_t, desired=desired.astype(np.float32),
                sub_dxyz=dxyz, sub_yaw=yaw, sub_jaw=jaw,
                done=np.float32(1.0 if (k_t + j) == N - 1 else 0.0),
                step_k=np.int64(j),
                prev_subgoal=prev_sub.copy(),
                task=task,
            ))
            prev_sub = np.array([dxyz[0], dxyz[1], dxyz[2], yaw, jaw], dtype=np.float32)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=20)
    args = ap.parse_args()

    all_rows = []; per_task = {}
    for d in args.in_dirs:
        for path in sorted(Path(d).glob("ep_*.npz")):
            data = np.load(path, allow_pickle=True)
            if not bool(data["success"]): continue
            rows = extract(data, args.stride)
            if rows:
                task = rows[0]["task"]
                per_task[task] = per_task.get(task, 0) + len(rows)
            all_rows.extend(rows)
    if not all_rows: print("no rows"); return
    arr = {}
    for k in [k for k in all_rows[0] if k != "task"]:
        arr[k] = np.stack([r[k] for r in all_rows], axis=0)
    tasks = sorted(per_task)
    task_to_id = {t: i for i, t in enumerate(tasks)}
    arr["task_id"] = np.array([task_to_id[r["task"]] for r in all_rows], dtype=np.int64)
    arr["task_list"] = np.array(tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arr)
    print(f"wrote {args.out}: {len(all_rows)} forward-dense rows (stride={args.stride})")
    for t, n in sorted(per_task.items()): print(f"  {t:<14} {n} rows")


if __name__ == "__main__":
    main()

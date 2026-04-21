"""Extract FORWARD AR training rows with MULTI-OBS conditioning.

Fix over extract_subgoals_forward.py: instead of conditioning on obs[0] for
every row, we emit training rows for every transition point in the demo.

For each transition point t_k (the moment subgoal k starts execution), and
for each remaining step j in 0..N-1-k:
  obs       = prop[t_k]
  achieved  = ach[t_k]
  desired   = episode's desired_goal
  step_k    = j
  prev_sub  = prior emitted subgoal (dxyz relative to ach[t_k]; zeros for j=0)
  target    = subgoal[k+j]  (dxyz relative to ach[t_k])
  done      = (k+j == N-1)

At eval time the planner is queried with obs_current and step_k counting from
the current planning session — exactly matching training. This lets us replan
mid-rollout without the obs distribution shift that the single-obs extractor
left us with.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np


def extract(d) -> list[dict]:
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

    rows = []
    task = str(d["task"]) if "task" in d.files else ""
    for k in range(N):
        t_k, _, _ = real[k]
        obs_k   = prop[t_k].astype(np.float32)
        ach_k   = ach[t_k].astype(np.float32)
        prev_sub = np.zeros(5, dtype=np.float32)
        for j in range(N - k):
            t_j, tgt_j, _ = real[k + j]
            dxyz = (tgt_j[:3] - ach_k).astype(np.float32)
            yaw  = np.float32(tgt_j[3])
            jaw  = np.float32(tgt_j[4])
            rows.append(dict(
                obs=obs_k, achieved=ach_k, desired=desired.astype(np.float32),
                sub_dxyz=dxyz, sub_yaw=yaw, sub_jaw=jaw,
                done=np.float32(1.0 if (k + j) == N - 1 else 0.0),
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
    args = ap.parse_args()

    all_rows = []; per_task = {}
    for d in args.in_dirs:
        for path in sorted(Path(d).glob("ep_*.npz")):
            data = np.load(path, allow_pickle=True)
            if not bool(data["success"]): continue
            rows = extract(data)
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
    print(f"wrote {args.out}: {len(all_rows)} forward-multi rows")
    for t, n in sorted(per_task.items()): print(f"  {t:<14} {n} rows")


if __name__ == "__main__":
    main()

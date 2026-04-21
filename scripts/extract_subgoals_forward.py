"""Extract FORWARD AR training rows with start-observation conditioning.

Mirrors extract_subgoals_backward.py but with forward step indexing.
At training time we use `obs[0]` as the proprio for every row, matching
how we'll query the planner at eval time (once per subgoal from start).

This makes the forward vs backward comparison apples-to-apples: both
planners see the same start observation, with different step orderings
and prev-subgoal chaining.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np


def extract_forward_from_demo(d) -> list[dict]:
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

    start_obs = prop[0].astype(np.float32)
    start_ach = ach[0].astype(np.float32)
    rows = []
    prev_sub = np.zeros(5, dtype=np.float32)
    for k_fwd in range(N):
        t, tgt, idx = real[k_fwd]
        dxyz = tgt[:3] - start_ach
        yaw  = tgt[3]; jaw = tgt[4]
        rows.append(dict(
            obs=start_obs,
            achieved=start_ach,
            desired=desired.astype(np.float32),
            sub_dxyz=dxyz.astype(np.float32),
            sub_yaw=np.float32(yaw),
            sub_jaw=np.float32(jaw),
            done=np.float32(1.0 if k_fwd == N - 1 else 0.0),
            step_k=np.int64(k_fwd),
            prev_subgoal=prev_sub.copy(),
            task=str(d["task"]) if "task" in d.files else "",
        ))
        prev_sub = np.array([dxyz[0], dxyz[1], dxyz[2], yaw, jaw], dtype=np.float32)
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
            rows = extract_forward_from_demo(data)
            if rows:
                task = rows[0]["task"]
                per_task[task] = per_task.get(task, 0) + len(rows)
            all_rows.extend(rows)
    arr = {}
    for k in [k for k in all_rows[0] if k != "task"]:
        arr[k] = np.stack([r[k] for r in all_rows], axis=0)
    tasks = sorted(per_task)
    task_to_id = {t: i for i, t in enumerate(tasks)}
    arr["task_id"] = np.array([task_to_id[r["task"]] for r in all_rows], dtype=np.int64)
    arr["task_list"] = np.array(tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arr)
    print(f"wrote {args.out}: {len(all_rows)} rows")
    for t, n in sorted(per_task.items()): print(f"  {t:<14} {n} rows")


if __name__ == "__main__":
    main()

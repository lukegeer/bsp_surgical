"""Extract (obs_at_transition, next_subgoal, done) training rows from
waypoint-logged demos.

For each demo we walk the timeline. At every frame where `wp_idx` changes
(including t=0 which is an implicit transition from "episode start" to wp0),
we emit one row:
  obs       = 19-d proprio at frame t
  achieved  = 3-d achieved_goal at frame t
  desired   = 3-d desired_goal at episode start
  subgoal   = next waypoint (5-d: xyz, yaw, jaw), relative to current achieved
  done      = True if this is the last subgoal of the episode

The subgoal is stored as (dx, dy, dz, yaw_target, jaw_target) where (dx,dy,dz)
is the residual from *current* achieved_goal. The actuator reconstructs
absolute xyz by adding achieved_goal back at execution time.

A unified dataset lets one model learn across all tasks.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np


def extract_from_demo(d) -> list[dict]:
    """Return list of row dicts. Assumes 6 keys: proprio, achieved, desired,
    actions, wp_idx, wp_target, wp_count (from collect_with_waypoints.py).

    Some tasks (PickAndPlace) return 6-d achieved/desired — take xyz only."""
    prop = d["proprio"]          # (T+1, D)
    ach  = np.asarray(d["achieved"])[..., :3]    # (T+1, 3)
    desired = np.asarray(d["desired"])[..., :3]  # (3,)
    wp_idx = d["wp_idx"]         # (T,)
    wp_tgt = d["wp_target"]      # (T, 5)
    T = wp_idx.shape[0]
    if T == 0:
        return []
    rows = []
    # Transition frames: t=0 (first subgoal) and every t where wp_idx changes.
    # The "obs_at_transition" is obs[t] — the state right when the actuator
    # starts pursuing wp_idx[t].
    last_idx = -1
    subgoals_seen: list[tuple[int, np.ndarray, int]] = []  # (start_t, target, idx)
    for t in range(T):
        if wp_idx[t] != last_idx:
            subgoals_seen.append((t, wp_tgt[t].copy(), int(wp_idx[t])))
            last_idx = int(wp_idx[t])

    # Filter out terminal "past-last" entries where target is zeros (wp_idx == wp_count).
    # These occur after the final real waypoint.
    real = [(t, tgt, idx) for (t, tgt, idx) in subgoals_seen
            if not np.allclose(tgt, 0.0)]
    if not real:
        return []
    prev_sub = np.zeros(5, dtype=np.float32)
    for k, (t, tgt, idx) in enumerate(real):
        is_done = (k == len(real) - 1)
        # Residual target from current achieved_goal.
        dxyz = tgt[:3] - ach[t]
        yaw  = tgt[3]
        jaw  = tgt[4]
        rows.append(dict(
            obs=prop[t].astype(np.float32),
            achieved=ach[t].astype(np.float32),
            desired=desired.astype(np.float32),
            sub_dxyz=dxyz.astype(np.float32),
            sub_yaw=np.float32(yaw),
            sub_jaw=np.float32(jaw),
            done=np.float32(1.0 if is_done else 0.0),
            step_k=np.int64(k),
            prev_subgoal=prev_sub.copy(),
            task=str(d["task"]) if "task" in d.files else "",
        ))
        # Record THIS subgoal as prev for the next row.
        prev_sub = np.array([dxyz[0], dxyz[1], dxyz[2], yaw, jaw], dtype=np.float32)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dirs", type=Path, nargs="+", required=True,
                    help="One or more dirs produced by collect_with_waypoints.py.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    all_rows = []
    per_task: dict[str, int] = {}
    for d in args.in_dirs:
        for path in sorted(Path(d).glob("ep_*.npz")):
            data = np.load(path, allow_pickle=True)
            rows = extract_from_demo(data)
            if rows:
                task = rows[0]["task"]
                per_task[task] = per_task.get(task, 0) + len(rows)
            all_rows.extend(rows)
    if not all_rows:
        print("no rows extracted"); return
    arr = {}
    keys = [k for k in all_rows[0] if k != "task"]
    for k in keys:
        arr[k] = np.stack([r[k] for r in all_rows], axis=0)
    arr["task_str"] = np.array([r["task"] for r in all_rows])
    # Encode task as integer index for convenience.
    tasks = sorted(per_task.keys())
    task_to_id = {t: i for i, t in enumerate(tasks)}
    arr["task_id"] = np.array([task_to_id[r["task"]] for r in all_rows], dtype=np.int64)
    arr["task_list"] = np.array(tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arr)
    print(f"wrote {args.out}: {len(all_rows)} rows across {len(per_task)} tasks")
    for t, n in sorted(per_task.items()):
        print(f"  {t:<14} {n:>5} rows  id={task_to_id[t]}")


if __name__ == "__main__":
    main()

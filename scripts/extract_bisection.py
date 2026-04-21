"""Extract (left_state, right_state) → midpoint_state training rows for a
bisection planner.

State = (xyz_ee, yaw_ee, jaw_cmd) — 5-d. Same format as oracle waypoints
so both endpoint (current) and goal states map into this space.

From each demo we sample random pairs of frames (i, k) with k > i + 1 and
label midpoint = frame (i+k)//2. This gives the model a distribution over
"where is the halfway point between arbitrary states along a demo path?"

The model, shared across all tree nodes, is reused recursively:
  h(left, right) = midpoint
At eval time:
  left  = (current_ee_pose, jaw_open=0.5)
  right = (desired_goal_xyz, yaw=0, jaw=-0.5 for pick-to-goal or +0.5 for release)
  build a binary tree of midpoints by repeated h() calls.
"""
from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path


def _frame_state(prop_t: np.ndarray, action_t: np.ndarray) -> np.ndarray:
    """Extract 5-d state (xyz, yaw, jaw) from a frame's proprio and action.
    proprio[0:3]  = ee xyz
    proprio[5]    = ee yaw (gripper roll)
    action[4]     = jaw command
    """
    xyz = prop_t[:3]
    yaw = prop_t[5]
    jaw = action_t[4]
    return np.array([xyz[0], xyz[1], xyz[2], yaw, jaw], dtype=np.float32)


def extract_pairs(demo, n_pairs_per_demo: int = 30, rng: np.random.RandomState | None = None) -> list[dict]:
    if rng is None: rng = np.random.RandomState(0)
    prop = demo["proprio"]
    acts = demo["actions"]
    desired = np.asarray(demo["desired"])[..., :3]
    task = str(demo["task"]) if "task" in demo.files else ""
    T = acts.shape[0]
    if T < 4: return []

    # Build full state sequence
    states = np.stack([_frame_state(prop[t], acts[t]) for t in range(T)])

    rows = []
    for _ in range(n_pairs_per_demo):
        i = rng.randint(0, T - 2)
        k = rng.randint(i + 2, T)
        mid = (i + k) // 2
        rows.append(dict(
            left=states[i],
            right=states[k],
            midpoint=states[mid],
            # Expose desired_goal so the model can contextualize
            desired=desired.astype(np.float32),
            task=task,
        ))

    # Always also include endpoint-to-endpoint pair with middle of the demo,
    # which is the distribution we use at inference.
    rows.append(dict(
        left=states[0],
        right=states[-1],
        midpoint=states[T // 2],
        desired=desired.astype(np.float32),
        task=task,
    ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs-per-demo", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    all_rows = []
    per_task: dict[str, int] = {}
    rng = np.random.RandomState(args.seed)
    for d in args.in_dirs:
        for path in sorted(Path(d).glob("ep_*.npz")):
            demo = np.load(path, allow_pickle=True)
            if not bool(demo["success"]): continue
            rows = extract_pairs(demo, args.pairs_per_demo, rng)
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
    print(f"wrote {args.out}: {len(all_rows)} bisection rows")
    for t, n in sorted(per_task.items()):
        print(f"  {t:<14} {n} rows")


if __name__ == "__main__":
    main()

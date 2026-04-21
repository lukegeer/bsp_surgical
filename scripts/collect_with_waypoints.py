"""Collect oracle demos and log the current waypoint index + target per step.

The oracle in SurRoL tracks its plan via self._waypoints (list of 5-d arrays
or None). A waypoint becomes None once achieved. The first non-None index is
the one being pursued.

Per step we record:
  obs[t]           — 19-d proprio
  action[t]        — 5-d action
  wp_idx[t]        — int, oracle's current waypoint index at step t
  wp_target[t]     — 5-d (xyz, yaw, jaw) waypoint being pursued
  wp_count         — total number of waypoints the oracle started with

A subgoal transition happens where wp_idx[t] != wp_idx[t-1].
"""
from __future__ import annotations
import argparse
import importlib
import time
from pathlib import Path

import numpy as np


TASK_REGISTRY = {
    "NeedleReach":      ("surrol.tasks.needle_reach_RL",    "NeedleReach"),
    "NeedlePick":       ("surrol.tasks.needle_pick_RL_2",   "NeedlePickRL"),
    "GauzeRetrieve":    ("surrol.tasks.gauze_retrieve_RL",  "GauzeRetrieve"),
    "PegTransfer":      ("surrol.tasks.peg_transfer_RL",    "PegTransferRL"),
    "MatchBoard":       ("surrol.tasks.match_board_RL",     "MatchBoard"),
    "PickAndPlace":     ("surrol.tasks.pick_and_place_RL",  "PickAndPlace"),
    "MatchBoardPanel":  ("surrol.tasks.match_board_panel_RL", "MatchBoardPanel"),
}


def _current_wp(env) -> tuple[int, np.ndarray | None, int]:
    """Return (current_idx, current_target, total_waypoints).

    current_idx is the first non-None index (or len(_waypoints) if done).
    """
    wps = getattr(env, "_waypoints", None)
    if wps is None:
        return -1, None, 0
    total = len(wps)
    for i, w in enumerate(wps):
        if w is not None:
            return i, np.asarray(w, dtype=np.float32), total
    return total, None, total


PROPRIO_DIM = 32  # Max across supported tasks (PickAndPlace is 31). Pad zeros.


def _pad_prop(v):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[0] >= PROPRIO_DIM: return v[:PROPRIO_DIM]
    return np.concatenate([v, np.zeros(PROPRIO_DIM - v.shape[0], dtype=np.float32)])


def collect(env, max_steps: int) -> dict:
    obs = env.reset()
    props = [_pad_prop(obs["observation"])]
    achs  = [np.asarray(obs["achieved_goal"], dtype=np.float32)]
    des0  = np.asarray(obs["desired_goal"],  dtype=np.float32)
    actions, wp_idxs, wp_targets = [], [], []
    total_wps = 0
    success = False
    for _ in range(max_steps):
        # Call oracle first so env._waypoints is populated (it's lazily init'd
        # on first call after reset in some tasks).
        a = env.get_oracle_action(obs)
        idx, tgt, total = _current_wp(env)
        total_wps = max(total_wps, total)
        wp_idxs.append(idx)
        wp_targets.append(tgt if tgt is not None else np.zeros(5, dtype=np.float32))
        obs, _, done, info = env.step(np.asarray(a, dtype=np.float32))
        actions.append(np.asarray(a, dtype=np.float32))
        props.append(_pad_prop(obs["observation"]))
        achs.append(np.asarray(obs["achieved_goal"], dtype=np.float32))
        if info.get("is_success"): success = True; break
        if done: break
    return dict(
        proprio=np.stack(props, axis=0),
        achieved=np.stack(achs, axis=0),
        desired=des0,
        actions=np.stack(actions, axis=0) if actions else np.zeros((0, 5), dtype=np.float32),
        wp_idx=np.asarray(wp_idxs, dtype=np.int32),
        wp_target=np.stack(wp_targets, axis=0) if wp_targets else np.zeros((0, 5), dtype=np.float32),
        wp_count=total_wps,
        success=success,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--num-episodes", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--keep-failures", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    saved = failed = 0
    t0 = time.time()
    for ep in range(args.num_episodes):
        path = args.out_dir / f"ep_{ep:05d}.npz"
        if path.exists(): saved += 1; continue
        np.random.seed(args.seed + ep)
        d = collect(env, args.max_steps)
        if not d["success"] and not args.keep_failures:
            failed += 1; continue
        np.savez_compressed(path, **d, task=args.task, episode_id=ep)
        saved += 1
        if (ep + 1) % 25 == 0:
            dt = time.time() - t0
            print(f"[{ep+1:>4}/{args.num_episodes}] saved={saved} failed={failed} ({(ep+1)/dt:.2f} ep/s)")
    print(f"done: saved={saved} failed={failed} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""Evaluate the adaptive bisection tree planner.

Per episode:
  1. Reset env. Observe.
  2. Initialize plan = [left_state, right_state] where
       left_state  = (ee_xyz_now, ee_yaw_now, jaw_open_cmd)
       right_state = (desired_goal, 0, task-dependent jaw terminal)
  3. Until plan has target_k segments (or depth limit):
       For every adjacent pair (s_a, s_b) in the plan, predict midpoint +
       uncertainty via MC dropout.
       Insert the midpoint with the HIGHEST uncertainty.
  4. Execute each subgoal in order via P-controller.

No per-task plan dict. The number and positions of subgoals emerge from
the bisection model's uncertainty landscape for each episode.
"""
from __future__ import annotations
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.bisection import BisectionModel


TASK_REGISTRY = {
    "NeedleReach":    ("surrol.tasks.needle_reach_RL",     "NeedleReach"),
    "NeedlePick":     ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve":  ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
    "PegTransfer":    ("surrol.tasks.peg_transfer_RL",     "PegTransferRL"),
    "MatchBoard":     ("surrol.tasks.match_board_RL",      "MatchBoard"),
    "PickAndPlace":   ("surrol.tasks.pick_and_place_RL",   "PickAndPlace"),
}


def _pad(v, S):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[0] < S: v = np.concatenate([v, np.zeros(S-v.shape[0], dtype=np.float32)])
    return v[:S]


def _device(req):
    return torch.device("cuda" if (req=="auto" and torch.cuda.is_available()) else req)


# Task-specific terminal-state heuristic for the RIGHT endpoint
def terminal_state(task: str, desired: np.ndarray):
    xyz = desired[:3]
    # For pick tasks the gripper holds something at the goal → jaw closed.
    # For reach, jaw doesn't matter; pick open.
    # For place-and-release (match board, pick and place), jaw is open (released).
    if task in ("NeedlePick", "GauzeRetrieve", "NeedleReach"):
        jaw = -0.5
    elif task in ("PegTransfer",):
        jaw = -0.5
    else:  # MatchBoard, PickAndPlace — plan concludes with release
        jaw = +0.5
    yaw = 0.0
    return np.array([xyz[0], xyz[1], xyz[2], yaw, jaw], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--bis-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--target-k", type=int, default=7,
                    help="Target plan length (segments + 1 endpoints → subgoals).")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--pos-tol", type=float, default=0.003)
    ap.add_argument("--hold-steps", type=int, default=8)
    ap.add_argument("--grasp-hold-steps", type=int, default=25)
    ap.add_argument("--mc-samples", type=int, default=8)
    ap.add_argument("--task-id-override", type=str, default=None)
    ap.add_argument("--replan-every", type=int, default=-1,
                    help="If > 0, re-build the tree from current state every N executed subgoals.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    bis_ck = torch.load(args.bis_ckpt, map_location=device, weights_only=False)
    task_list = list(bis_ck["task_list"])
    bis = BisectionModel(state_dim=bis_ck["state_dim"],
                          num_tasks=len(task_list),
                          hidden=bis_ck["hidden"],
                          dropout=bis_ck["dropout"]).to(device).eval()
    bis.load_state_dict(bis_ck["model"])
    query_task = args.task_id_override or args.task
    task_id_int = task_list.index(query_task) if query_task in task_list else 0

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def build_plan(obs, target_k: int):
        """Adaptive tree expansion. Returns list of (x,y,z,yaw,jaw) subgoals."""
        v = _pad(obs["observation"], S)
        desired = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
        left = np.array([v[0], v[1], v[2], v[5], 0.5], dtype=np.float32)
        right = terminal_state(args.task, desired)
        plan = [left, right]

        # Adaptive expansion
        while len(plan) < target_k:
            # Compute midpoint + uncertainty for each adjacent pair
            best_seg = None; best_unc = -1.0; best_mid = None
            for i in range(len(plan) - 1):
                L = torch.from_numpy(plan[i]).unsqueeze(0).to(device)
                R = torch.from_numpy(plan[i+1]).unsqueeze(0).to(device)
                D = torch.from_numpy(desired).unsqueeze(0).to(device)
                T = torch.tensor([task_id_int], device=device, dtype=torch.long)
                mean, std = bis.predict_with_uncertainty(L, R, D, T, n_samples=args.mc_samples)
                # Uncertainty = mean std over xyz dimensions
                unc = float(std[0, :3].mean().item())
                if unc > best_unc:
                    best_unc = unc; best_seg = i; best_mid = mean.squeeze(0).cpu().numpy().astype(np.float32)
            # Insert the most-uncertain segment's midpoint
            plan = plan[:best_seg+1] + [best_mid] + plan[best_seg+1:]
        return plan

    use_roll = args.task in ("NeedlePick", "PegTransfer")
    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        plan = build_plan(obs, args.target_k)
        total = 0; success = False; sub_log = []
        prev_jaw = 0.5

        for idx, sub in enumerate(plan):
            # sub = (x, y, z, yaw, jaw)
            target_xyz = sub[:3].astype(np.float32)
            jaw_sign = float(np.sign(sub[4])) * 0.5
            if abs(jaw_sign) < 0.1: jaw_sign = 0.5
            target_roll = float(sub[3]) if use_roll else None

            # Special-case: the final subgoal's xyz IS desired_goal by
            # construction; no override needed.

            steps_this = 0; arrived = False; min_d = float("inf")
            while steps_this < args.max_steps_per_wp and total < args.max_steps:
                v = _pad(obs["observation"], S)
                ee_now = v[:3]
                g_vec = (target_xyz - ee_now).astype(np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                a[:3] = np.clip(args.pd_gain * g_vec, -1.0, 1.0)
                if target_roll is not None:
                    cr = float(v[5])
                    dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
                    a[3] = 0.0 if abs(dr) < 0.05 else float(np.clip(args.pd_gain_roll * dr, -0.3, 0.3))
                else:
                    dr = 0.0; a[3] = 0.0
                a[4] = jaw_sign
                a = np.clip(a, -1.0, 1.0)
                obs, _, env_done, info = env.step(a)
                total += 1; steps_this += 1
                d_xyz = float(np.linalg.norm(target_xyz - _pad(obs["observation"], S)[:3]))
                min_d = min(min_d, d_xyz)
                roll_ok = target_roll is None or abs(dr) < 0.05
                if d_xyz < args.pos_tol and roll_ok:
                    arrived = True
                    is_grasp_event = (prev_jaw > 0) and (jaw_sign < 0)
                    hold_n = args.grasp_hold_steps if is_grasp_event else args.hold_steps
                    hold_a = a.copy(); hold_a[3] = 0.0; hold_a[4] = jaw_sign
                    for _ in range(hold_n):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(hold_a); total += 1
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if env_done or total >= args.max_steps: break
            sub_log.append(dict(idx=idx, xyz=target_xyz.tolist(), jaw=jaw_sign,
                                 arrived=arrived, min_d=round(min_d, 4), steps=steps_this))
            prev_jaw = jaw_sign
            if success or total >= args.max_steps: break
            # Optional: rebuild tree from current obs every N subgoals
            if args.replan_every > 0 and (idx+1) % args.replan_every == 0 and idx+1 < len(plan):
                remaining = args.target_k - (idx+1)
                new_plan = build_plan(obs, remaining + 1)
                plan = plan[:idx+1] + new_plan[1:]

        successes.append(success); step_counts.append(total)
        per_ep.append(dict(ep=i, success=success, steps=total,
                            plan_len=len(plan), subs=sub_log))
        print(f"  ep {i:2d} success={int(success)} plan_len={len(plan)} steps={total}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== ADAPTIVE BISECTION ({args.task}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}  wallclock: {dt:.1f}s")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, success_rate=rate,
                         mean_steps=float(np.mean(step_counts)),
                         per_episode=per_ep), f, indent=2)


if __name__ == "__main__":
    main()

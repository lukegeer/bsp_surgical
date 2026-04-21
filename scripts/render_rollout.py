"""Render one successful rollout per task as an mp4, for the demo.

Uses the same controller stack as eval_iql.py (IQL + rule planner + PD).
Saves one best rollout per task to out_dir/<task>.mp4.
"""
from __future__ import annotations
import argparse
import importlib
from pathlib import Path

import cv2
import numpy as np
import torch

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.inference.primitive_library import REGISTRY as PRIMS, Waypoint
from bsp_surgical.inference.llm_planner import make_planner


TASK_REGISTRY = {
    "NeedleReach":   ("surrol.tasks.needle_reach_RL", "NeedleReach"),
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
}


def _obs_dim_pad(obs, S):
    v = np.asarray(obs["observation"], dtype=np.float32)
    if v.shape[0] < S:
        v = np.concatenate([v, np.zeros(S - v.shape[0], dtype=np.float32)])
    elif v.shape[0] > S:
        v = v[:S]
    return v


def rollout(task: str, pi: SplitActionPolicy, S: int, device, seed: int,
            pd_gain: float = 15.0, pd_gain_roll: float = 3.0,
            max_steps: int = 200, max_steps_per_wp: int = 80):
    mod, cls = TASK_REGISTRY[task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    np.random.seed(seed); obs = env.reset()
    plan = make_planner("rule").plan(task, obs)
    frames = [env.render("rgb_array")]
    total = 0; success = False
    for name in plan:
        wp = PRIMS[name](obs, {})
        while True:
            if total >= max_steps: break
            v = _obs_dim_pad(obs, S)
            ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)
                       if wp.feedback == "achieved" else v[:3])
            g_vec = (wp.target_xyz - ee_now).astype(np.float32)
            g = torch.from_numpy(np.concatenate([g_vec, [wp.target_jaw]])
                                  .astype(np.float32)).unsqueeze(0).to(device)
            s = torch.from_numpy(v).unsqueeze(0).to(device)
            with torch.no_grad():
                a = pi.act(s, g).squeeze(0).cpu().numpy()
            a[:3] = np.clip(pd_gain * g_vec, -1.0, 1.0)
            if wp.target_roll is not None:
                d_roll = (wp.target_roll - float(v[5]) + np.pi/2) % np.pi - np.pi/2
                a[3] = 0.0 if abs(d_roll) < (wp.roll_tol or 0.05) \
                       else float(np.clip(pd_gain_roll * d_roll, -0.3, 0.3))
            else:
                d_roll = 0.0
                a[3] = 0.0
            a[4] = wp.target_jaw if abs(wp.target_jaw) > 0.1 else 0.0
            a = np.clip(a, -1.0, 1.0)
            obs, _, done, info = env.step(a)
            total += 1
            frames.append(env.render("rgb_array"))
            d_xyz = float(np.linalg.norm(
                (np.asarray(obs["achieved_goal"], dtype=np.float32)
                 if wp.feedback == "achieved" else _obs_dim_pad(obs, S)[:3])
                - wp.target_xyz))
            roll_ok = wp.target_roll is None or abs(d_roll) < (wp.roll_tol or 0.05)
            if d_xyz < (wp.pos_tol or 0.003) and roll_ok:
                for _ in range(wp.min_hold_steps):
                    if total >= max_steps: break
                    obs, _, _, info = env.step(a)
                    total += 1
                    frames.append(env.render("rgb_array"))
                    if info.get("is_success"): success = True; break
                break
            if info.get("is_success"): success = True; break
            if done or total >= max_steps: break
        if success or total >= max_steps: break
    return frames, success


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+",
                    default=["NeedleReach", "NeedlePick", "GauzeRetrieve"])
    ap.add_argument("--max-tries", type=int, default=5,
                    help="Try up to this many seeds per task to find one success.")
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=H).to(device).eval()
    pi.load_state_dict(ck["pi"])

    for task in args.tasks:
        for k in range(args.max_tries):
            seed = args.seed_start + k
            frames, success = rollout(task, pi, S, device, seed)
            if success or k == args.max_tries - 1:
                h, w, _ = frames[0].shape
                out = args.out_dir / f"{task}_{'ok' if success else 'fail'}_seed{seed}.mp4"
                vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                      args.fps, (w, h))
                for f in frames:
                    vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                vw.release()
                print(f"[{task}] seed={seed} success={success} frames={len(frames)} -> {out}")
                break


if __name__ == "__main__":
    main()

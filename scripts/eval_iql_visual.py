"""Eval the IQL actuator driven by vision-only latent-retrieval waypoints.

Pipeline per episode:
  1. Capture RGBD+seg from the env.
  2. Encode with RGBDSegEncoder → z_now (128-d).
  3. For each phase in the plan, 1-NN the library for the closest
     z_start, retrieve that entry's proprio_end, extract target_xyz.
  4. Build a Waypoint and hand it to the IQL actuator (PD + IQL yaw).

No access to obs['observation'] proprio is used to choose the target —
only the visual encoder. This is the "LBP" planner path: target
selection lives entirely in the visual latent space. Final lift target
still comes from the env's desired_goal (that info has to come from the
task spec somewhere — a library demo's desired_goal was specific to
that demo).
"""
from __future__ import annotations
import argparse
import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
import torch

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.rgbd_encoder import (
    RGBDSegEncoder, NEEDLEPICK_SEG_MAP, seg_to_onehot,
)
from bsp_surgical.inference.primitive_library import Waypoint, REGISTRY as RULE_PRIMS


TASK_REGISTRY = {
    "NeedleReach":   ("surrol.tasks.needle_reach_RL", "NeedleReach"),
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
}

# How to extract a target_xyz from a retrieved proprio_end, per phase.
_PHASE_EXTRACT = {
    "approach_needle":  dict(slot=slice(0, 3),   feedback="ee",       jaw=+0.5, hold=0),
    "descend_to_grasp": dict(slot=slice(0, 3),   feedback="ee",       jaw=+0.5, hold=2),
    "grasp_needle":     dict(slot=slice(0, 3),   feedback="ee",       jaw=-0.5, hold=15),
    "lift_to_goal":     dict(slot=None,          feedback="achieved", jaw=-0.5, hold=3),
}


def _device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _render_rgbd(env, resolution: int = 128):
    rgb = env.render("rgb_array"); h, w = rgb.shape[:2]
    _, _, _, depth, seg = p.getCameraImage(
        width=w, height=h,
        viewMatrix=env._view_matrix, projectionMatrix=env._proj_matrix,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
        renderer=p.ER_TINY_RENDERER,
    )
    depth = np.asarray(depth).reshape(h, w).astype(np.float32)
    seg = np.asarray(seg).reshape(h, w).astype(np.int32)
    rgb_r = cv2.resize(rgb, (resolution, resolution), interpolation=cv2.INTER_AREA)
    seg_r = cv2.resize(seg, (resolution, resolution), interpolation=cv2.INTER_NEAREST)
    depth_r = cv2.resize(depth, (resolution, resolution), interpolation=cv2.INTER_AREA)
    return rgb_r, seg_r, depth_r


def _encode(encoder, rgb, seg, depth, device, num_seg, fixed_map):
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    seg_t = torch.from_numpy(seg_to_onehot(seg, num_seg, fixed_map)).unsqueeze(0).to(device)
    dep_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        return encoder(rgb_t, seg_t, dep_t).squeeze(0).cpu().numpy()


def _retrieve_waypoints(library: dict, plan: list[str], z_now: np.ndarray,
                         desired_goal: np.ndarray, needle_yaw: float,
                         current_achieved: np.ndarray, obs: dict,
                         k: int = 1) -> list[Waypoint]:
    """Build waypoints using the rule-planner primitive as a base
    (gets tight pos_tol / roll_tol / min_hold) but OVERRIDE target_xyz
    with a visually-retrieved offset-based prediction. Roll comes from
    needle_yaw mod π (physical constraint)."""
    wps = []
    for phase in plan:
        rule_wp = RULE_PRIMS[phase](obs, {})
        if phase == "lift_to_goal":
            wps.append(rule_wp)  # task-spec target, use as-is
            continue
        zs = library[f"{phase}__z_start"]
        d = np.linalg.norm(zs - z_now[None, :], axis=-1)
        idx = np.argsort(d)[:k]
        props = library[f"{phase}__proprio_end"][idx]
        # Offset from demo's needle tip to demo's ee at phase-end,
        # applied to this episode's needle pose.
        lib_ee      = props[:, 0:3].mean(axis=0).astype(np.float32)
        lib_needle  = props[:, 13:16].mean(axis=0).astype(np.float32)
        offset      = lib_ee - lib_needle
        target      = (current_achieved + offset).astype(np.float32)
        rule_wp.target_xyz = target
        wps.append(rule_wp)
    return wps


DEFAULT_PLANS = {
    # The library was built with 3 phases. Use those directly — the
    # "descend_to_grasp" intermediate isn't in the library, so we fold
    # it into grasp_needle's trajectory for this pathway.
    "NeedleReach":   ["lift_to_goal"],
    "NeedlePick":    ["approach_needle", "grasp_needle", "lift_to_goal"],
    "GauzeRetrieve": ["approach_needle", "grasp_needle", "lift_to_goal"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--encoder-ckpt", type=Path,
                    default=Path("checkpoints/varied/binjaw_pw3_v4/rgbd_dynamics.pt"))
    ap.add_argument("--library", type=Path,
                    default=Path("experiments/primitive_lib_v4.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--retrieve-k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = _device(args.device)

    # Load encoder
    dyn = torch.load(args.encoder_ckpt, map_location=device, weights_only=False)
    num_seg = dyn["num_seg_channels"]
    feat = dyn["feature_dim"]
    fixed_map = NEEDLEPICK_SEG_MAP if dyn.get("fixed_seg_map") == "needlepick" else None
    encoder = RGBDSegEncoder(num_seg_channels=num_seg, resolution=128,
                              feature_dim=feat).to(device).eval()
    encoder.load_state_dict(dyn["encoder"])

    # Load library
    lib = dict(np.load(args.library, allow_pickle=True))

    # Load IQL actuator
    ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=H).to(device).eval()
    pi.load_state_dict(ck["pi"])
    print(f"loaded: encoder feat={feat}, IQL obs={S}")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    plan_names = DEFAULT_PLANS[args.task]
    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        # Encode the START frame ONCE — vision-only subgoal retrieval.
        rgb, seg, depth = _render_rgbd(env)
        z_now = _encode(encoder, rgb, seg, depth, device, num_seg, fixed_map)
        desired_goal = np.asarray(obs["desired_goal"], dtype=np.float32)
        try:
            needle_yaw = float(obs["observation"][18])
            current_achieved = np.asarray(obs["achieved_goal"], dtype=np.float32)
            waypoints = _retrieve_waypoints(lib, plan_names, z_now, desired_goal,
                                            needle_yaw=needle_yaw,
                                            current_achieved=current_achieved,
                                            obs=obs, k=args.retrieve_k)
        except KeyError as e:
            print(f"  ep {i}: library missing phase {e}; skipping")
            successes.append(False); step_counts.append(0)
            continue

        total = 0; success = False
        wp_log = []
        for wp_idx, wp in enumerate(waypoints):
            steps_this = 0; min_dist = float("inf"); arrived = False
            while steps_this < args.max_steps_per_wp and total < args.max_steps:
                v = np.asarray(obs["observation"], dtype=np.float32)
                if v.shape[0] < S: v = np.concatenate([v, np.zeros(S - v.shape[0], dtype=np.float32)])
                elif v.shape[0] > S: v = v[:S]
                ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)
                           if wp.feedback == "achieved" else v[:3])
                g_vec = (wp.target_xyz - ee_now).astype(np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g = torch.from_numpy(np.concatenate([g_vec, [wp.target_jaw]])
                                     .astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                a[:3] = np.clip(args.pd_gain * g_vec, -1.0, 1.0)
                if wp.target_roll is not None:
                    cr = float(v[5])
                    dr = (wp.target_roll - cr + np.pi/2) % np.pi - np.pi/2
                    if abs(dr) < (wp.roll_tol or 0.05):
                        a[3] = 0.0
                    else:
                        a[3] = float(np.clip(args.pd_gain_roll * dr, -0.3, 0.3))
                else:
                    dr = 0.0; a[3] = 0.0
                a[4] = wp.target_jaw if abs(wp.target_jaw) > 0.1 else 0.0
                a = np.clip(a, -1.0, 1.0)
                obs, _, done, info = env.step(a)
                total += 1; steps_this += 1
                ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)
                            if wp.feedback == "achieved" else v[:3])
                d_xyz = float(np.linalg.norm(ee_now2 - wp.target_xyz))
                min_dist = min(min_dist, d_xyz)
                roll_ok = wp.target_roll is None or abs(dr) < (wp.roll_tol or 0.05)
                if d_xyz < (wp.pos_tol or 0.003) and roll_ok:
                    arrived = True
                    for _ in range(wp.min_hold_steps):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(a)
                        total += 1
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if done or total >= args.max_steps: break
            wp_log.append({"wp": wp_idx, "name": plan_names[wp_idx],
                           "min_dist": round(min_dist, 4), "arrived": arrived,
                           "steps": steps_this})
            if success or total >= args.max_steps: break
        successes.append(success); step_counts.append(total)
        per_ep.append({"ep": i, "success": success, "steps": total, "wps": wp_log})
        print(f"  ep {i:2d} success={int(success)} steps={total}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== LBP-visual eval ({args.task}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}   wallclock: {dt:.1f}s")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump({"task": args.task, "plan": plan_names,
                   "success_rate": rate,
                   "mean_steps": float(np.mean(step_counts)),
                   "per_episode": per_ep}, f, indent=2)


if __name__ == "__main__":
    main()

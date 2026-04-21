"""Evaluate the inverse dynamics with a primitive-planner over phase latents.

Given an ordered phase plan (e.g. [approach_needle, grasp_needle, lift_to_goal]):
for each phase we pick a phase-end latent from the library. Default retrieval
is 1-NN by the episode-start latent distance (so the library entry that came
from a scene most similar to the current start gets picked). The inverse then
drives from z_now toward each retrieved z_phase_end in order.

This is the deterministic baseline that the LLM planner will slot into: same
library, same inverse, but the LLM chooses which primitives to use and in
what order given the task name + start/goal descriptions.

Usage:
  python scripts/eval_primitive_plan.py \\
    --task NeedlePick --num-episodes 30 \\
    --dynamics-ckpt checkpoints/varied/binjaw_pw3_v4/rgbd_dynamics.pt \\
    --library experiments/primitive_lib_v4.npz \\
    --plan approach_needle grasp_needle lift_to_goal \\
    --out-dir eval/varied/v4_primitive_plan
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import pybullet as p

from bsp_surgical.models.rgbd_encoder import (
    RGBDSegEncoder, NEEDLEPICK_SEG_MAP, seg_to_onehot,
)
from bsp_surgical.models.dynamics import InverseDynamics


TASK_REGISTRY = {
    "NeedleReach": ("surrol.tasks.needle_reach_RL", "NeedleReach"),
    "NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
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
    return encoder(rgb_t, seg_t, dep_t)


def retrieve_phase_latent(lib, phase, z_start_now, k: int = 1):
    """1-NN retrieval: find the library entry whose z_start_of_ep is closest
    to z_start_now, return its z_end (phase-end latent)."""
    z_starts = lib[f"{phase}__z_start"]     # (N, D)
    z_ends = lib[f"{phase}__z_end"]         # (N, D)
    d = np.linalg.norm(z_starts - z_start_now, axis=-1)
    order = np.argsort(d)[:k]
    return z_ends[order]                     # (k, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--max-oracle-steps", type=int, default=150)
    ap.add_argument("--dynamics-ckpt", type=Path, required=True)
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--plan", nargs="+",
                    default=["approach_needle", "grasp_needle", "lift_to_goal"],
                    help="Ordered phase names the policy should visit.")
    ap.add_argument("--retrieve-k", type=int, default=1,
                    help=">1 takes the centroid of the top-k nearest library entries.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-stride", type=int, default=1,
                    help="Actions per chunk to execute before re-encoding (1=reactive).")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = _device(args.device)
    dyn = torch.load(args.dynamics_ckpt, map_location=device, weights_only=False)
    num_seg = dyn["num_seg_channels"]
    feat = dyn["feature_dim"]
    fixed_map = NEEDLEPICK_SEG_MAP if dyn.get("fixed_seg_map") == "needlepick" else None
    proprio_dim = int(dyn.get("proprio_dim", 0))
    encoder = RGBDSegEncoder(num_seg_channels=num_seg, resolution=128, feature_dim=feat).to(device).eval()
    encoder.load_state_dict(dyn["encoder"])
    inverse = InverseDynamics(
        latent_dim=feat, action_dim=5,
        hidden=dyn["inverse_hidden"], chunk_size=dyn["chunk_size"],
        proprio_dim=proprio_dim,
    ).to(device).eval()
    inverse.load_state_dict(dyn["inverse"])
    chunk = dyn["chunk_size"]
    jaw_is_binary = bool(dyn.get("jaw_is_binary", False))
    print(f"loaded encoder feat={feat} chunk={chunk} proprio={proprio_dim} fixed_seg={dyn.get('fixed_seg_map')}")
    print(f"plan: {args.plan}")

    lib = dict(np.load(args.library, allow_pickle=True))
    phase_names = [str(n) for n in lib["phase_names"]]
    for p_ in args.plan:
        assert p_ in phase_names, f"phase {p_} not in library (have {phase_names})"

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    successes, step_counts, per_ep_detail = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        # capture goal via oracle (for comparison only — we don't use goal frame directly)
        np.random.seed(args.seed + i); obs = env.reset()
        for _ in range(args.max_oracle_steps):
            a = env.get_oracle_action(obs); obs, _, d_, info = env.step(a)
            if info.get("is_success") or d_: break
        goal_frame = _render_rgbd(env)

        np.random.seed(args.seed + i); obs = env.reset()
        start_frame = _render_rgbd(env)
        with torch.no_grad():
            z_start_now = _encode(encoder, *start_frame, device, num_seg, fixed_map)
            z_goal = _encode(encoder, *goal_frame, device, num_seg, fixed_map)
        z_start_np = z_start_now.squeeze(0).detach().cpu().numpy()

        # retrieve one subgoal latent per phase
        subgoal_z = []
        for phase in args.plan:
            retrieved = retrieve_phase_latent(lib, phase, z_start_np, k=args.retrieve_k)
            mean = retrieved.mean(axis=0) if args.retrieve_k > 1 else retrieved[0]
            subgoal_z.append(torch.from_numpy(mean).float().unsqueeze(0).to(device))
        # append terminal oracle-goal as final waypoint to anchor the lift endpoint
        waypoints = subgoal_z + [z_goal]

        steps_per_wp = max(1, args.max_steps // len(waypoints))
        total = 0; success = False; wp_mindists = []
        for wp_idx, w in enumerate(waypoints):
            steps_this = 0; min_dist = float("inf")
            while steps_this < steps_per_wp and total < args.max_steps:
                rgb, seg, depth = _render_rgbd(env)
                z_now = _encode(encoder, rgb, seg, depth, device, num_seg, fixed_map)
                dist = (z_now - w).norm().item()
                min_dist = min(min_dist, dist)
                with torch.no_grad():
                    if proprio_dim > 0 and isinstance(obs, dict) and "observation" in obs:
                        prop = torch.from_numpy(
                            np.asarray(obs["observation"], dtype=np.float32)
                        ).unsqueeze(0).to(device)
                        action = inverse(z_now, w, prop)
                    else:
                        action = inverse(z_now, w)
                chunk_np = (action.squeeze(0).cpu().numpy() if chunk > 1
                            else action.cpu().numpy().reshape(1, -1))
                stride = min(max(1, args.chunk_stride), len(chunk_np))
                for a_step in chunk_np[:stride]:
                    a = np.clip(a_step, -1.0, 1.0)
                    if jaw_is_binary:
                        a[-1] = 0.5 if a_step[-1] > 0 else -0.5
                    obs, _, d_, info = env.step(a)
                    total += 1; steps_this += 1
                    if info.get("is_success"): success = True; break
                    if d_ or total >= args.max_steps: break
                if success or total >= args.max_steps: break
            wp_mindists.append(round(min_dist, 3))
            if success or total >= args.max_steps: break
        successes.append(success); step_counts.append(total)
        per_ep_detail.append({"ep": i, "success": success, "steps": total, "min_dist_per_wp": wp_mindists})
        print(f"  ep {i:2d} success={int(success)} steps={total} wp_mindist={wp_mindists}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== PRIMITIVE-PLAN EVAL ({args.plan}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}")
    print(f"  wallclock: {dt:.1f}s")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump({
            "success_rate": rate,
            "mean_steps": float(np.mean(step_counts)),
            "plan": args.plan,
            "retrieve_k": args.retrieve_k,
            "per_episode": per_ep_detail,
        }, f, indent=2)
    print(f"wrote {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()

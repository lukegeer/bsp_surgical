"""Debug eval: give the policy an ORACLE-CHOSEN subgoal (the frame just
before the jaw closes on a successful oracle rollout) and then the
final goal frame. This tests whether the inverse dynamics model can
complete the pick task IF it had access to a perfect "ready-to-grasp"
subgoal. If success jumps from 0% -> high with this help, then the
bottleneck is subgoal *generation*, not the inverse dynamics itself —
and the fix is to improve the diffusion subgoal generator (or rerank
against an anchor bank of real pre-grasp states)."""
import argparse
import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import pybullet as p

from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder, seg_to_onehot, NEEDLEPICK_SEG_MAP
from bsp_surgical.models.dynamics import InverseDynamics


TASK_REGISTRY = {
    "NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
}


def _device(req: str) -> torch.device:
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def _render_rgbd(env, resolution: int):
    rgb = env.render("rgb_array")
    h, w = rgb.shape[:2]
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


def _encode(encoder, rgb, seg, depth, device, num_seg_channels, fixed_map=None):
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    seg_t = torch.from_numpy(seg_to_onehot(seg, num_seg_channels, fixed_map)).unsqueeze(0).to(device)
    depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device)
    return encoder(rgb_t, seg_t, depth_t)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    parser.add_argument("--num-episodes", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--max-oracle-steps", type=int, default=150)
    parser.add_argument("--dynamics-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--latent-gate-eps", type=float, default=-1,
                        help="If > 0, advance to next waypoint only once ||z_now - z_wp|| drops "
                             "below this threshold (else use fixed step budget per waypoint).")
    parser.add_argument("--steps-per-wp", type=int, default=None,
                        help="Fixed steps per waypoint (default max_steps // n_waypoints).")
    parser.add_argument("--chunk-stride", type=int, default=1,
                        help="Number of actions to execute from each chunk before re-encoding. "
                             "1 = fully reactive (re-encode every step). chunk_size = fully "
                             "open-loop (old behaviour). Small stride reduces compounding error.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)
    print(f"device: {device}")

    dyn = torch.load(args.dynamics_ckpt, map_location=device, weights_only=False)
    num_seg = dyn["num_seg_channels"]
    encoder = RGBDSegEncoder(
        num_seg_channels=num_seg, resolution=128,
        feature_dim=dyn["feature_dim"], dropout=dyn.get("dropout", 0.0),
    ).to(device)
    encoder.load_state_dict(dyn["encoder"])
    encoder.eval()
    proprio_dim = int(dyn.get("proprio_dim", 0))
    inverse = InverseDynamics(
        latent_dim=dyn["feature_dim"], action_dim=5,
        hidden=dyn["inverse_hidden"], chunk_size=dyn["chunk_size"],
        proprio_dim=proprio_dim,
        dropout=dyn.get("dropout", 0.0),
    ).to(device)
    inverse.load_state_dict(dyn["inverse"])
    inverse.eval()
    chunk = dyn["chunk_size"]
    jaw_is_binary = bool(dyn.get("jaw_is_binary", False))
    seg_fixed_map = NEEDLEPICK_SEG_MAP if dyn.get("fixed_seg_map") == "needlepick" else None
    print(f"loaded encoder feature_dim={dyn['feature_dim']}, inverse chunk={chunk}, "
          f"jaw_is_binary={jaw_is_binary}")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    successes, step_counts = [], []
    subgoal_hits, goal_hits = 0, 0
    t0 = time.time()
    for i in range(args.num_episodes):
        # --- Phase 1: oracle-chosen subgoal + goal capture ---
        np.random.seed(args.seed + i)
        obs = env.reset()
        subgoal_frame = None
        prev_jaw = None
        for _ in range(args.max_oracle_steps):
            a = env.get_oracle_action(obs)
            jaw = a[4]
            # Transition from open (jaw>0) to closed (jaw<0): capture the state
            # RIGHT BEFORE stepping. This is "gripper ready to grasp, jaw open".
            if subgoal_frame is None and prev_jaw is not None and prev_jaw > 0 and jaw < 0:
                subgoal_frame = _render_rgbd(env, 128)
            prev_jaw = jaw
            obs, _, done, info = env.step(a)
            if info.get("is_success") or done:
                break
        if subgoal_frame is None:
            # no grasp happened (oracle failed or task has no grasp) — use final frame
            subgoal_frame = _render_rgbd(env, 128)
        goal_frame = _render_rgbd(env, 128)

        # --- Phase 2: reset, encode waypoints, run policy ---
        np.random.seed(args.seed + i)
        obs = env.reset()
        z_subgoal = _encode(encoder, *subgoal_frame, device, num_seg, seg_fixed_map)
        z_goal = _encode(encoder, *goal_frame, device, num_seg, seg_fixed_map)
        waypoints = [z_subgoal, z_goal]

        steps_per_wp = (args.steps_per_wp if args.steps_per_wp
                        else args.max_steps // len(waypoints))
        total = 0
        success = False
        hit_subgoal = False
        for wp_idx, w in enumerate(waypoints):
            steps_this = 0
            # track min distance for diagnostics
            min_dist = float("inf")
            while steps_this < steps_per_wp and total < args.max_steps:
                rgb, seg, depth = _render_rgbd(env, 128)
                z_now = _encode(encoder, rgb, seg, depth, device, num_seg, seg_fixed_map)
                dist = (z_now - w).pow(2).sum().sqrt().item()
                min_dist = min(min_dist, dist)
                if args.latent_gate_eps > 0 and dist < args.latent_gate_eps:
                    break  # reached this waypoint
                with torch.no_grad():
                    if proprio_dim > 0 and isinstance(obs, dict) and "observation" in obs:
                        prop = torch.from_numpy(
                            np.asarray(obs["observation"], dtype=np.float32)
                        ).unsqueeze(0).to(device)
                        action = inverse(z_now, w, prop)
                    else:
                        action = inverse(z_now, w)
                if chunk > 1:
                    chunk_np = action.squeeze(0).cpu().numpy()
                else:
                    chunk_np = action.cpu().numpy().reshape(1, -1)
                stride = min(max(1, args.chunk_stride), len(chunk_np))
                for a_step in chunk_np[:stride]:
                    a = np.clip(a_step, -1.0, 1.0)
                    if jaw_is_binary:
                        a[-1] = 0.5 if a_step[-1] > 0 else -0.5
                    obs, _, done, info = env.step(a)
                    total += 1
                    steps_this += 1
                    if info.get("is_success"):
                        success = True; break
                    if done or total >= args.max_steps:
                        break
                if success or total >= args.max_steps:
                    break
            print(f"  ep {i:2d} wp{wp_idx}: min_dist={min_dist:.3f}  steps={steps_this}")
            if wp_idx == 0 and min_dist < float("inf"):
                hit_subgoal = True
            if success or total >= args.max_steps:
                break
        if hit_subgoal:
            subgoal_hits += 1
        if success:
            goal_hits += 1
        successes.append(success)
        step_counts.append(total)

    dt = time.time() - t0
    rate = float(np.mean(successes))
    print(f"\n=== ORACLE-SUBGOAL EVAL ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}")
    print(f"  wallclock: {dt:.1f}s")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump({
            "success_rate": rate,
            "mean_steps": float(np.mean(step_counts)),
            "per_episode_success": successes,
            "per_episode_steps": step_counts,
        }, f, indent=2)
    print(f"wrote {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()

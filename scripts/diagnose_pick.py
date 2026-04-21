"""Diagnostic rollout for NeedlePick. Runs one oracle episode + one policy
episode and prints, per step, the jaw logit, the policy 5-dim action, and
key env-state signals (tip-to-needle distance, needle position, gripper
state) so we can see WHERE the policy breaks.

Usage:
  python scripts/diagnose_pick.py \\
      --dynamics-ckpt checkpoints/pick_sd/dynamics/rgbd_dynamics.pt \\
      --max-steps 80 --seed 43 --out-file logs/diag_pick.jsonl
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
import pybullet as p

from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder, seg_to_onehot
from bsp_surgical.models.dynamics import InverseDynamics


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _render(env, resolution=128):
    import cv2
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


def _encode(encoder, rgb, seg, depth, device, num_seg):
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    seg_t = torch.from_numpy(seg_to_onehot(seg, num_seg)).unsqueeze(0).to(device)
    depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device)
    return encoder(rgb_t, seg_t, depth_t)


def _obs_summary(obs, env):
    """Fish out tip position and needle position from obs for diagnostics.
    SurRoL envs expose obs as dict with 'observation' (np.ndarray).
    NeedlePick obs layout (from needle_pick_RL_2.py):
      [tip_xyz, tip_rpy, jaw_state, needle_pos, needle_quat, ...]
    We slice loosely and also read the first body from pybullet."""
    o = obs["observation"] if isinstance(obs, dict) else obs
    tip = o[:3]
    goal = obs["desired_goal"] if isinstance(obs, dict) and "desired_goal" in obs else None
    ag = obs.get("achieved_goal") if isinstance(obs, dict) else None
    return {
        "tip_xyz": [float(x) for x in tip[:3]],
        "achieved_goal": [float(x) for x in ag] if ag is not None else None,
        "desired_goal": [float(x) for x in goal] if goal is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamics-ckpt", type=Path, required=True)
    ap.add_argument("--task", default="NeedlePick")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--max-oracle-steps", type=int, default=150)
    ap.add_argument("--out-file", type=Path, default=Path("logs/diag_pick.jsonl"))
    args = ap.parse_args()

    device = _device()
    print(f"device: {device}")
    dyn = torch.load(args.dynamics_ckpt, map_location=device, weights_only=False)
    num_seg = dyn["num_seg_channels"]
    feat = dyn["feature_dim"]
    chunk = dyn["chunk_size"]
    jaw_is_binary = bool(dyn.get("jaw_is_binary", False))
    print(f"ckpt feat={feat} chunk={chunk} jaw_is_binary={jaw_is_binary}")

    encoder = RGBDSegEncoder(num_seg_channels=num_seg, resolution=128, feature_dim=feat).to(device)
    encoder.load_state_dict(dyn["encoder"])
    encoder.eval()
    inverse = InverseDynamics(latent_dim=feat, action_dim=5,
                              hidden=dyn["inverse_hidden"], chunk_size=chunk).to(device)
    inverse.load_state_dict(dyn["inverse"])
    inverse.eval()

    TASK_REGISTRY = {
        "NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    }
    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    # Pass 1: run oracle to get terminal frame for goal encoding
    np.random.seed(args.seed)
    obs = env.reset()
    oracle_steps = 0
    oracle_succeeded = False
    oracle_jaw_trace = []
    for _ in range(args.max_oracle_steps):
        a = env.get_oracle_action(obs)
        oracle_jaw_trace.append(float(a[-1]))
        obs, _, done, info = env.step(a)
        oracle_steps += 1
        if info.get("is_success"):
            oracle_succeeded = True
            break
        if done:
            break
    goal_rgb, goal_seg, goal_depth = _render(env)
    print(f"oracle: succeeded={oracle_succeeded} steps={oracle_steps}")
    print(f"oracle jaw values observed: unique={sorted(set(round(x,3) for x in oracle_jaw_trace))}")

    # Pass 2: run policy
    np.random.seed(args.seed)
    obs = env.reset()
    z_goal = _encode(encoder, goal_rgb, goal_seg, goal_depth, device, num_seg)

    records = []
    total = 0
    success = False
    while total < args.max_steps:
        rgb, seg, depth = _render(env)
        z_now = _encode(encoder, rgb, seg, depth, device, num_seg)
        with torch.no_grad():
            action_chunk = inverse(z_now, z_goal)  # (1, K, 5)
        if chunk > 1:
            chunk_np = action_chunk.squeeze(0).cpu().numpy()
        else:
            chunk_np = action_chunk.cpu().numpy().reshape(1, -1)

        for step_in_chunk, a_step in enumerate(chunk_np):
            raw = a_step.copy()
            a = np.clip(a_step, -1.0, 1.0)
            jaw_logit = float(raw[-1])
            if jaw_is_binary:
                a[-1] = 0.5 if raw[-1] > 0 else -0.5
            summary = _obs_summary(obs, env)
            obs, reward, done, info = env.step(a)
            rec = {
                "t": total,
                "chunk_idx": step_in_chunk,
                "action_xyz": [float(x) for x in raw[:3]],
                "action_rpy": [float(x) for x in raw[3:4]],
                "jaw_logit": jaw_logit,
                "jaw_act": float(a[-1]),
                "success": bool(info.get("is_success", False)),
                **summary,
            }
            records.append(rec)
            total += 1
            if info.get("is_success"):
                success = True
                break
            if done or total >= args.max_steps:
                break
        if success or total >= args.max_steps:
            break

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} records -> {args.out_file}")
    print(f"policy: success={success} total_steps={total}")

    # Quick aggregate prints
    jaw_logits = np.array([r["jaw_logit"] for r in records])
    print(f"jaw logit: mean={jaw_logits.mean():.3f} std={jaw_logits.std():.3f} "
          f"min={jaw_logits.min():.3f} max={jaw_logits.max():.3f} "
          f"frac>0={(jaw_logits>0).mean():.2%}")
    xyz = np.array([r["action_xyz"] for r in records])
    print(f"action xyz abs mean per-dim: {np.abs(xyz).mean(axis=0).round(3).tolist()}")
    if records[0]["achieved_goal"] is not None:
        first = np.array(records[0]["achieved_goal"])
        last = np.array(records[-1]["achieved_goal"])
        goal = np.array(records[-1]["desired_goal"])
        print(f"achieved_goal start={first.round(3).tolist()} "
              f"end={last.round(3).tolist()} "
              f"goal={goal.round(3).tolist()} "
              f"end_dist_to_goal={np.linalg.norm(last-goal):.3f}")


if __name__ == "__main__":
    main()

"""Evaluate the action-diffusion policy end-to-end.

Loads frozen encoder + ActionDiffusion, runs the policy with the goal
frame captured from an oracle rollout, reports success rate.

Replaces the MLP InverseDynamics inference path with DDIM-sampled
action chunks — preserving multi-modality at test time.
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
import torch

from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder, seg_to_onehot
from bsp_surgical.models.action_diffusion import ActionDiffusion


TASK_REGISTRY = {
    "NeedleReach": ("surrol.tasks.needle_reach_RL", "NeedleReach"),
    "NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
}


def _device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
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


def _encode(encoder, rgb, seg, depth, device, num_seg):
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    seg_t = torch.from_numpy(seg_to_onehot(seg, num_seg)).unsqueeze(0).to(device)
    depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device)
    return encoder(rgb_t, seg_t, depth_t)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    parser.add_argument("--num-episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--max-oracle-steps", type=int, default=150)
    parser.add_argument("--encoder-ckpt", type=Path, required=True)
    parser.add_argument("--action-diffusion-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--binary-jaw", action="store_true",
                        help="Snap jaw action to ±1 at execution (ignores diffusion jaw magnitude).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)
    print(f"device: {device}")

    # Load diffusion ckpt first — if it has an updated encoder (end-to-end
    # trained), use that; otherwise fall back to the separate encoder ckpt.
    diff_ckpt = torch.load(args.action_diffusion_ckpt, map_location=device, weights_only=False)
    if "encoder" in diff_ckpt:
        num_seg = diff_ckpt["num_seg_channels"]
        encoder = RGBDSegEncoder(
            num_seg_channels=num_seg, resolution=128,
            feature_dim=diff_ckpt["feature_dim"],
            dropout=diff_ckpt.get("encoder_dropout", 0.0),
        ).to(device)
        encoder.load_state_dict(diff_ckpt["encoder"])
        encoder.eval()
        print(f"using end-to-end trained encoder from action_diffusion.pt")
    else:
        enc_ckpt = torch.load(args.encoder_ckpt, map_location=device, weights_only=False)
        num_seg = enc_ckpt["num_seg_channels"]
        encoder = RGBDSegEncoder(
            num_seg_channels=num_seg, resolution=128,
            feature_dim=enc_ckpt["feature_dim"], dropout=enc_ckpt.get("dropout", 0.0),
        ).to(device)
        encoder.load_state_dict(enc_ckpt["encoder"])
        encoder.eval()
    diffusion = ActionDiffusion(
        latent_dim=diff_ckpt["feature_dim"],
        chunk_size=diff_ckpt["chunk_size"],
        action_dim=diff_ckpt["action_dim"],
        hidden=diff_ckpt["hidden"],
        num_timesteps=diff_ckpt["num_timesteps"],
    ).to(device)
    diffusion.load_state_dict(diff_ckpt["diffusion"])
    diffusion.eval()
    chunk = diff_ckpt["chunk_size"]
    print(f"loaded encoder feature_dim={enc_ckpt['feature_dim']}, action-diff chunk={chunk}")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    successes, step_counts = [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        # capture goal via oracle
        np.random.seed(args.seed + i)
        obs = env.reset()
        for _ in range(args.max_oracle_steps):
            a = env.get_oracle_action(obs)
            obs, _, done, info = env.step(a)
            if info.get("is_success") or done:
                break
        goal_rgb, goal_seg, goal_depth = _render_rgbd(env, 128)

        # reset + rollout with action diffusion
        np.random.seed(args.seed + i)
        obs = env.reset()
        z_goal = _encode(encoder, goal_rgb, goal_seg, goal_depth, device, num_seg)

        total = 0
        success = False
        while total < args.max_steps:
            rgb, seg, depth = _render_rgbd(env, 128)
            z_now = _encode(encoder, rgb, seg, depth, device, num_seg)
            a_chunk = diffusion.sample(z_now, z_goal,
                                        num_inference_steps=args.inference_steps)
            a_np = a_chunk.squeeze(0).cpu().numpy()  # (K, A)
            for a_step in a_np:
                a = np.clip(a_step, -1.0, 1.0)
                if args.binary_jaw:
                    a[-1] = 1.0 if a[-1] > 0 else -1.0
                obs, _, done, info = env.step(a)
                total += 1
                if info.get("is_success"):
                    success = True; break
                if done or total >= args.max_steps:
                    break
            if success or total >= args.max_steps:
                break
        successes.append(success)
        step_counts.append(total)
        if (i + 1) % 5 == 0:
            partial = sum(successes) / len(successes)
            print(f"  ep {i+1}/{args.num_episodes}: running success={partial:.1%}")

    dt = time.time() - t0
    rate = float(np.mean(successes))
    print(f"\n=== action-diffusion policy ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}")
    print(f"  wallclock: {dt:.1f}s")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump({
            "success_rate": rate, "mean_steps": float(np.mean(step_counts)),
            "per_episode_success": successes, "per_episode_steps": step_counts,
        }, f, indent=2)
    print(f"wrote {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()

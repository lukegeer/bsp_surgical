"""Record a 1-episode rollout where the policy follows an oracle-chosen
subgoal (frame captured just before the jaw closes on the oracle's
rollout) and then the final goal frame. Useful for debugging: do we
actually reach the subgoal? Do we get stuck on the final goal?"""
import argparse
import importlib
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
import torch

from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder, seg_to_onehot
from bsp_surgical.models.dynamics import InverseDynamics


TASK_REGISTRY = {
    "NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
}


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
    return rgb, rgb_r, seg_r, depth_r


def _encode(encoder, rgb, seg, depth, dev, num_seg):
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(dev) / 255.0
    seg_t = torch.from_numpy(seg_to_onehot(seg, num_seg)).unsqueeze(0).to(dev)
    depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(dev)
    return encoder(rgb_t, seg_t, depth_t)


def _overlay(frame, lines, color=(255, 255, 255), bg=(0, 0, 0)):
    img = frame.copy()
    y0 = 24
    for i, line in enumerate(lines):
        y = y0 + i * 22
        cv2.rectangle(img, (8, y - 16), (8 + len(line) * 9, y + 4), bg, -1)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASK_REGISTRY), default="NeedlePick")
    parser.add_argument("--dynamics-ckpt", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--max-oracle-steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--binary-jaw", action="store_true")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dev = "mps"
    dyn = torch.load(args.dynamics_ckpt, map_location=dev, weights_only=False)
    num_seg = dyn["num_seg_channels"]
    encoder = RGBDSegEncoder(
        num_seg_channels=num_seg, resolution=128, feature_dim=dyn["feature_dim"],
        dropout=dyn.get("dropout", 0.0),
    ).to(dev)
    encoder.load_state_dict(dyn["encoder"])
    encoder.eval()
    inv = InverseDynamics(
        latent_dim=dyn["feature_dim"], action_dim=5,
        hidden=dyn["inverse_hidden"], chunk_size=dyn["chunk_size"],
        dropout=dyn.get("dropout", 0.0),
    ).to(dev)
    inv.load_state_dict(dyn["inverse"])
    inv.eval()
    chunk = dyn["chunk_size"]

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    # --- Phase 1: oracle rollout to capture subgoal + final goal frames ---
    np.random.seed(args.seed)
    obs = env.reset()
    full_subgoal, rgb_sg, seg_sg, depth_sg = None, None, None, None
    prev_jaw = None
    for _ in range(args.max_oracle_steps):
        a = env.get_oracle_action(obs)
        jaw = a[4]
        if rgb_sg is None and prev_jaw is not None and prev_jaw > 0 and jaw < 0:
            # capture "about to grasp" state right before the jaw-close step
            full_subgoal, rgb_sg, seg_sg, depth_sg = _render_rgbd(env, 128)
        prev_jaw = jaw
        obs, _, done, info = env.step(a)
        if info.get("is_success") or done:
            break
    full_goal, rgb_g, seg_g, depth_g = _render_rgbd(env, 128)
    if rgb_sg is None:
        print("warning: no jaw-close transition found; using final frame as subgoal")
        full_subgoal, rgb_sg, seg_sg, depth_sg = full_goal, rgb_g, seg_g, depth_g

    # --- Phase 2: reset, encode waypoints, run policy ---
    np.random.seed(args.seed)
    obs = env.reset()
    z_sg = _encode(encoder, rgb_sg, seg_sg, depth_sg, dev, num_seg)
    z_goal = _encode(encoder, rgb_g, seg_g, depth_g, dev, num_seg)
    waypoints = [("subgoal", z_sg), ("goal", z_goal)]

    # Title + "here's the subgoal" and "here's the goal" frames
    frames_out = []
    full_init, *_ = _render_rgbd(env, 128)
    title = _overlay(full_init, [
        f"Task: {args.task}   seed={args.seed}",
        "Oracle-subgoal policy rollout",
        f"Waypoints: {len(waypoints)}",
    ])
    for _ in range(args.fps * 2):
        frames_out.append(title)
    sg_title = _overlay(full_subgoal, [
        "THIS is the oracle-chosen SUBGOAL",
        "(gripper about to grasp, jaw still open)",
    ], color=(0, 255, 255))
    for _ in range(args.fps * 2):
        frames_out.append(sg_title)
    gl_title = _overlay(full_goal, [
        "THIS is the final GOAL frame",
        "(task success state)",
    ], color=(0, 255, 0))
    for _ in range(args.fps * 2):
        frames_out.append(gl_title)

    # Execute
    steps_per_wp = max(1, args.max_steps // len(waypoints))
    total = 0
    success = False
    min_d_sg, min_d_goal = float("inf"), float("inf")
    for wp_idx, (wp_name, w) in enumerate(waypoints):
        steps_this = 0
        while steps_this < steps_per_wp and total < args.max_steps:
            full, rgb, seg, depth = _render_rgbd(env, 128)
            z_now = _encode(encoder, rgb, seg, depth, dev, num_seg)
            d_sg = torch.linalg.norm(z_now - z_sg, dim=-1).item()
            d_goal = torch.linalg.norm(z_now - z_goal, dim=-1).item()
            min_d_sg = min(min_d_sg, d_sg)
            min_d_goal = min(min_d_goal, d_goal)
            with torch.no_grad():
                action = inv(z_now, w)
            if chunk > 1:
                chunk_np = action.squeeze(0).cpu().numpy()
            else:
                chunk_np = action.cpu().numpy().reshape(1, -1)
            a_first = chunk_np[0]
            jaw_disp = 1.0 if a_first[4] > 0 else -1.0 if args.binary_jaw else a_first[4]
            frames_out.append(_overlay(full, [
                f"step {total}  wp={wp_name}",
                f"d(subgoal)={d_sg:.2f}  d(goal)={d_goal:.2f}",
                f"a=[{a_first[0]:+.2f},{a_first[1]:+.2f},{a_first[2]:+.2f},{a_first[3]:+.2f}]",
                f"jaw={jaw_disp:+.2f}",
            ]))
            for a_step in chunk_np:
                a = np.clip(a_step, -1.0, 1.0)
                if args.binary_jaw:
                    a[-1] = 1.0 if a[-1] > 0 else -1.0
                obs, _, done, info = env.step(a)
                total += 1
                steps_this += 1
                if info.get("is_success"):
                    success = True; break
                if done or total >= args.max_steps:
                    break
            if success or total >= args.max_steps:
                break

    full_final, *_ = _render_rgbd(env, 128)
    end = _overlay(full_final, [
        f"FINAL  step {total}",
        f"min d(subgoal)={min_d_sg:.2f}  min d(goal)={min_d_goal:.2f}",
        f"Success: {success}",
    ], color=(0, 255, 0) if success else (255, 0, 0))
    for _ in range(args.fps * 3):
        frames_out.append(end)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    if str(args.out).lower().endswith(".gif"):
        imageio.mimsave(str(args.out), frames_out, fps=args.fps)
    else:
        imageio.mimsave(str(args.out), frames_out, fps=args.fps,
                        codec="libx264", pixelformat="yuv420p", quality=8)
    png_dir = args.out.with_suffix("")
    png_dir.mkdir(exist_ok=True)
    for i, f in enumerate(frames_out):
        imageio.imwrite(str(png_dir / f"frame_{i:04d}.png"), f)

    print(f"saved {args.out}  ({len(frames_out)} frames)")
    print(f"  + PNG frames in {png_dir}/")
    print(f"min_d_subgoal={min_d_sg:.3f}  min_d_goal={min_d_goal:.3f}  success={success}  steps={total}")


if __name__ == "__main__":
    main()

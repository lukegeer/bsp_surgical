"""Directly compare a saved training frame with a fresh eval-time render of
what should be the identical scene state (env reset). If pixels differ,
our eval is OOD from training even though the scene is fixed."""
import importlib
import numpy as np
import pybullet as p
import cv2
from pathlib import Path

TASK = ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL")


def render_full(env, res=128):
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
    rgb_r = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_AREA).astype(np.uint8)
    seg_r = cv2.resize(seg, (res, res), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    depth_r = cv2.resize(depth, (res, res), interpolation=cv2.INTER_AREA).astype(np.float32)
    return rgb_r, seg_r, depth_r


def main():
    mod, cls = TASK
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    env.reset()
    rgb_e, seg_e, depth_e = render_full(env)
    rgb_e2, _, _ = render_full(env)
    print(f"eval render1 vs render2 (same env state) rgb diff: "
          f"{np.abs(rgb_e.astype(int)-rgb_e2.astype(int)).mean():.3f}")

    p0 = Path("data/needle_pick_sd/ep_00000.npz")
    d = np.load(p0)
    rgb_t = d["images"][0]
    seg_t = d["segmentation"][0]
    depth_t = d["depth"][0]

    rgb_diff = np.abs(rgb_t.astype(int) - rgb_e.astype(int)).mean()
    print(f"rgb abs mean diff: {rgb_diff:.3f} (0 = identical, expect near 0)")
    print(f"  rgb train min/mean/max: {rgb_t.min()}/{rgb_t.mean():.1f}/{rgb_t.max()}")
    print(f"  rgb eval  min/mean/max: {rgb_e.min()}/{rgb_e.mean():.1f}/{rgb_e.max()}")

    seg_train_unique = sorted(np.unique(seg_t).tolist())
    seg_eval_unique = sorted(np.unique(seg_e).tolist())
    print(f"seg unique train: {seg_train_unique}")
    print(f"seg unique eval : {seg_eval_unique}")

    depth_diff = np.abs(depth_t - depth_e).mean()
    print(f"depth abs mean diff: {depth_diff:.4f}")
    print(f"  depth train min/mean/max: {depth_t.min():.3f}/{depth_t.mean():.3f}/{depth_t.max():.3f}")
    print(f"  depth eval  min/mean/max: {depth_e.min():.3f}/{depth_e.mean():.3f}/{depth_e.max():.3f}")

    # Also compare to training frame -1 (terminal)
    rgb_t_last = d["images"][-1]
    diff_to_last = np.abs(rgb_e.astype(int) - rgb_t_last.astype(int)).mean()
    print(f"\nfor reference: rgb abs mean diff between eval-reset and train-TERMINAL: {diff_to_last:.3f}")


if __name__ == "__main__":
    main()

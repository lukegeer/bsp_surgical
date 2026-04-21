"""Sanity check: does our trained Diffusion Policy reach targets?

Uses the ORACLE waypoints as the "planner" and DP as the actuator. For each
oracle waypoint, we set desired_goal to that waypoint (or use it as the
obs to encode) and let DP output actions until we reach it or time out.

This is the minimum bar: "if we hand DP a correct target, does it hit it?"
If yes → DP is our actuator. If no → fall back to P-controller.
"""
from __future__ import annotations
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from bsp_surgical.external.dp_model.diffusion.conditional_unet1d import ConditionalUnet1D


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


@torch.no_grad()
def dp_predict(model, scheduler, glob, horizon, action_dim, device, n_inference_steps=10):
    """Sample an action sequence from DP via DDPM denoising."""
    batch = 1
    act = torch.randn(batch, horizon, action_dim, device=device)
    scheduler.set_timesteps(n_inference_steps)
    for t in scheduler.timesteps:
        noise_pred = model(act, t.expand(batch).to(device),
                             global_cond=glob.unsqueeze(0))
        act = scheduler.step(noise_pred, t, act).prev_sample
    return act.squeeze(0).cpu().numpy()  # (H, A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--dp-ckpt", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-action-steps", type=int, default=4,
                    help="Execute this many actions from each DP rollout before re-planning.")
    args = ap.parse_args()
    device = torch.device(args.device)

    ck = torch.load(args.dp_ckpt, map_location=device, weights_only=False)
    model = ConditionalUnet1D(input_dim=ck["action_dim"],
                               global_cond_dim=ck["global_cond_dim"]).to(device).eval()
    model.load_state_dict(ck["model"])
    scheduler = DDPMScheduler(num_train_timesteps=ck["num_train_timesteps"],
                               beta_schedule="squaredcos_cap_v2",
                               clip_sample=True, prediction_type="epsilon")
    obs_dim = ck["obs_dim"]; horizon = ck["horizon"]; action_dim = ck["action_dim"]
    n_obs = ck["n_obs_steps"]
    print(f"DP loaded: obs_dim={obs_dim} horizon={horizon} n_obs_steps={n_obs}")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def run_ep(ep_i):
        np.random.seed(args.seed + ep_i); obs = env.reset()
        prev_obs = _pad(obs["observation"], obs_dim)
        total = 0
        success = False
        for step in range(250):
            curr_obs = _pad(obs["observation"], obs_dim)
            obs_ctx = np.concatenate([prev_obs, curr_obs])
            ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            des = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
            glob = torch.from_numpy(np.concatenate([obs_ctx, ach, des]).astype(np.float32)).to(device)
            acts = dp_predict(model, scheduler, glob, horizon, action_dim, device, n_inference_steps=10)
            # Execute first n_action_steps
            for k in range(min(args.n_action_steps, horizon)):
                a = np.clip(acts[k], -1.0, 1.0)
                prev_obs = _pad(obs["observation"], obs_dim)
                obs, _, done, info = env.step(a); total += 1
                if info.get("is_success"): success = True; break
                if done: break
            if success or total >= 250: break
        return success, total

    successes = 0; steps_sum = 0
    for i in range(args.num_episodes):
        s, t = run_ep(i)
        successes += int(s); steps_sum += t
        print(f"  ep {i:2d} success={int(s)} steps={t}", flush=True)
    print(f"\n=== DP standalone ({args.task}): {successes}/{args.num_episodes} "
           f"= {successes/args.num_episodes:.1%}  mean_steps={steps_sum/args.num_episodes:.1f} ===")


if __name__ == "__main__":
    main()

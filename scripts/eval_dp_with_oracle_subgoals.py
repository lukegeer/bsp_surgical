"""Test DP as a low-level actuator: feed it oracle waypoints as subgoals
one at a time and let DP drive to each.

Setup per episode:
  1. env.reset() + env.get_oracle_action() to populate env._waypoints
  2. For each oracle waypoint (xyz, yaw, jaw):
     - set desired_goal_substitute = waypoint[:3]
     - DP sees (obs, achieved_goal, desired_goal=waypoint) → action sequence
     - execute actions; advance when within pos_tol of this waypoint
  3. Report success (did env say is_success?)

This is the right protocol: DP is the actuator, oracle provides the plan.
"""
from __future__ import annotations
import argparse
import importlib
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
    act = torch.randn(1, horizon, action_dim, device=device)
    scheduler.set_timesteps(n_inference_steps)
    for t in scheduler.timesteps:
        noise_pred = model(act, t.expand(1).to(device), global_cond=glob.unsqueeze(0))
        act = scheduler.step(noise_pred, t, act).prev_sample
    return act.squeeze(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--dp-ckpt", type=Path.__call__ if False else str, required=True)
    ap.add_argument("--num-episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-action-steps", type=int, default=4)
    ap.add_argument("--max-steps-per-wp", type=int, default=60)
    ap.add_argument("--max-total-steps", type=int, default=350)
    ap.add_argument("--pos-tol", type=float, default=0.005)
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

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    successes = 0
    per_ep_details = []
    for ep_i in range(args.num_episodes):
        np.random.seed(args.seed + ep_i); obs = env.reset()
        # Populate oracle waypoints
        env.get_oracle_action(obs)
        wps = [w for w in env._waypoints if w is not None]

        prev_obs = _pad(obs["observation"], obs_dim)
        total = 0; success = False
        arrived_per = []

        for wp in wps:
            target_xyz = np.asarray(wp[:3], dtype=np.float32)
            # Treat this waypoint as the "desired_goal" fed to DP
            steps_this = 0; arrived = False; min_d = float("inf")
            while steps_this < args.max_steps_per_wp and total < args.max_total_steps:
                curr_obs = _pad(obs["observation"], obs_dim)
                obs_ctx = np.concatenate([prev_obs, curr_obs])
                ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                glob = torch.from_numpy(np.concatenate([obs_ctx, ach, target_xyz]).astype(np.float32)).to(device)
                acts = dp_predict(model, scheduler, glob, horizon, action_dim, device)
                for k in range(min(args.n_action_steps, horizon)):
                    a = np.clip(acts[k], -1.0, 1.0)
                    prev_obs = _pad(obs["observation"], obs_dim)
                    obs, _, done, info = env.step(a); total += 1; steps_this += 1
                    ee = _pad(obs["observation"], obs_dim)[:3]
                    d = float(np.linalg.norm(target_xyz - ee))
                    min_d = min(min_d, d)
                    if d < args.pos_tol: arrived = True; break
                    if info.get("is_success"): success = True; break
                    if done or total >= args.max_total_steps: break
                if arrived or success or done or total >= args.max_total_steps: break
            arrived_per.append((arrived, min_d, steps_this))
            if success or total >= args.max_total_steps: break

        if info.get("is_success"): success = True
        successes += int(success)
        per_ep_details.append(dict(ep=ep_i, success=success, steps=total, arrived=arrived_per))
        print(f"  ep {ep_i:2d} success={int(success)} total={total} arrived={[a[0] for a in arrived_per]} "
               f"min_d_mm={[round(a[1]*1000,1) for a in arrived_per]}", flush=True)

    rate = successes / args.num_episodes
    print(f"\n=== DP + ORACLE SUBGOALS ({args.task}): {successes}/{args.num_episodes} = {rate:.1%} ===")


if __name__ == "__main__":
    from pathlib import Path
    main()

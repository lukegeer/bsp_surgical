"""LLM + hand-coded primitives: the pure SayCan baseline.

No learned regressor in the loop. The LLM picks a phase sequence, and
each phase executes a fixed geometric formula:

  approach         : target = achieved + (0, 0, 0.075), jaw open
  descend          : target = achieved + (0, 0, 0.048), jaw open
  grasp            : target = achieved + (0, 0, 0.048), jaw close, long hold
  lift_up          : target = current_ee + (0, 0, 0.075), jaw close
  translate        : target = (desired_xy, current_z), jaw close
  descend_to_place : target = desired + (0, 0, 0.02), jaw close
  release          : target = current_ee, jaw open
  reach_goal       : target = desired, jaw = keep

These constants were estimated once from mixed-task demo data and are
TASK-AGNOSTIC. This gives zero-shot behavior: the LLM can plan any new
task in the vocabulary, and primitives execute without retraining.

Compare to:
  - eval_ar_subgoal.py (pure AR, learned, task-dependent, variable plan)
  - eval_llm_hybrid.py (LLM + learned regressor)
"""
from __future__ import annotations
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from bsp_surgical.models.iql import SplitActionPolicy


TASK_REGISTRY = {
    "NeedleReach":    ("surrol.tasks.needle_reach_RL",     "NeedleReach"),
    "NeedlePick":     ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve":  ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
    "PegTransfer":    ("surrol.tasks.peg_transfer_RL",     "PegTransferRL"),
    "MatchBoard":     ("surrol.tasks.match_board_RL",      "MatchBoard"),
    "PickAndPlace":   ("surrol.tasks.pick_and_place_RL",   "PickAndPlace"),
}


def _device(req):
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _pad(v, S):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[0] < S: v = np.concatenate([v, np.zeros(S - v.shape[0], dtype=np.float32)])
    elif v.shape[0] > S: v = v[:S]
    return v


# (target_fn, jaw, feedback, hold_steps)
def compute_target(phase, obs, S):
    v = _pad(obs["observation"], S)
    ee  = v[:3]
    ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
    des = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
    if phase == "approach":
        return ach + np.array([0, 0, 0.075], dtype=np.float32), +0.5, "ee", 3
    if phase == "descend":
        return ach + np.array([0, 0, 0.048], dtype=np.float32), +0.5, "ee", 3
    if phase == "grasp":
        return ach + np.array([0, 0, 0.048], dtype=np.float32), -0.5, "ee", 25
    if phase == "lift_up":
        return ee  + np.array([0, 0, 0.075], dtype=np.float32), -0.5, "ee", 5
    if phase == "translate":
        return np.array([des[0], des[1], ee[2]], dtype=np.float32), -0.5, "ee", 5
    if phase == "descend_to_place":
        return des + np.array([0, 0, 0.020], dtype=np.float32), -0.5, "ee", 5
    if phase == "release":
        return ee.copy(), +0.5, "ee", 5
    if phase == "reach_goal":
        return des, -0.5, "achieved", 3
    raise ValueError(f"unknown phase {phase}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--llm-plans", type=Path, default=Path("eval/llm_plans.json"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--pos-tol", type=float, default=0.002)
    ap.add_argument("--roll-tol", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    plans = json.loads(args.llm_plans.read_text())
    plan_phases = plans[args.task]["phases"]
    print(f"LLM plan for {args.task}: {plan_phases}")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    use_roll = args.task in ("NeedlePick", "PegTransfer")

    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        total = 0; success = False
        sub_log = []

        for phase_idx, phase in enumerate(plan_phases):
            target_xyz, jaw_sign, feedback, hold_n = compute_target(phase, obs, S)
            # Yaw: for needle/peg, align roll with object yaw (obs[18])
            target_roll = None
            if use_roll and phase in ("approach", "descend", "grasp"):
                o = np.asarray(obs["observation"])
                if len(o) > 18:
                    target_roll = float(o[18] % np.pi)

            steps_this = 0; arrived = False; min_d = float("inf")
            while steps_this < args.max_steps_per_wp and total < args.max_steps:
                v = _pad(obs["observation"], S)
                ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                           if feedback == "achieved" else v[:3])
                g_vec = (target_xyz - ee_now).astype(np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                a[:3] = np.clip(args.pd_gain * g_vec, -1.0, 1.0)
                if target_roll is not None:
                    cr = float(v[5])
                    dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
                    a[3] = 0.0 if abs(dr) < args.roll_tol else float(np.clip(args.pd_gain_roll * dr, -0.3, 0.3))
                else:
                    dr = 0.0; a[3] = 0.0
                a[4] = jaw_sign
                a = np.clip(a, -1.0, 1.0)
                obs, _, env_done, info = env.step(a)
                total += 1; steps_this += 1
                ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                            if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                min_d = min(min_d, d_xyz)
                roll_ok = target_roll is None or abs(dr) < args.roll_tol
                if d_xyz < args.pos_tol and roll_ok:
                    arrived = True
                    hold_a = a.copy(); hold_a[3] = 0.0; hold_a[4] = jaw_sign
                    for _ in range(hold_n):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(hold_a); total += 1
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if env_done or total >= args.max_steps: break

            sub_log.append(dict(phase=phase, idx=phase_idx, arrived=arrived,
                                 min_d=round(min_d, 4), steps=steps_this))
            if success or total >= args.max_steps: break

        successes.append(success); step_counts.append(total)
        per_ep.append(dict(ep=i, success=success, steps=total, phases=sub_log))

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== LLM-PRIMITIVES ({args.task}, plan={plan_phases}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  wallclock: {dt:.1f}s")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, llm_plan=plan_phases,
                         success_rate=rate,
                         mean_steps=float(np.mean(step_counts)),
                         per_episode=per_ep), f, indent=2)


if __name__ == "__main__":
    main()

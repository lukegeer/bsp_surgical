"""Eval a BACKWARD autoregressive subgoal regressor.

Protocol per episode:
  1. Reset env. Observe.
  2. Query the backward regressor N times with step_k_bwd = 0, 1, ..., N-1.
     Each query feeds the previous backward-emitted subgoal as prev_subgoal.
     Stop when the model emits done=True (indicating we've generated
     sg_0, the first subgoal to execute).
  3. Reverse the emitted list to get forward execution order:
        [sg_0, sg_1, ..., sg_{N-1}]
  4. Execute each in forward order via the P-controller.
  5. After each executed subgoal, optionally re-plan backward from current
     obs for closed-loop replanning (controlled by --replan flag).

Key theoretical claim (LBP): forward autoregressive compounds errors
toward the goal. Backward generation compounds errors toward the start.
For manipulation, the grasp/place subgoals (nearest the goal) are
precision-critical — backward generation should be more accurate there.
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
from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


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


def _device(req):
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--reg-ckpt", type=Path, required=True,
                    help="Backward regressor checkpoint (same arch as forward).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--max-subgoals", type=int, default=10)
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--pos-tol", type=float, default=0.001)
    ap.add_argument("--roll-tol", type=float, default=0.05)
    ap.add_argument("--hold-steps", type=int, default=8)
    ap.add_argument("--grasp-hold-steps", type=int, default=25)
    ap.add_argument("--replan", action="store_true",
                    help="Re-generate the backward plan from current obs "
                         "after each executed subgoal.")
    ap.add_argument("--replan-every-steps", type=int, default=0,
                    help="Rebuild the backward plan from current obs every N env.step calls.")
    ap.add_argument("--no-desired-goal-snap", action="store_true",
                    help="Disable snapping final target to desired_goal; use the model's "
                         "predicted dxyz instead.")
    ap.add_argument("--oracle-yaw", action="store_true",
                    help="Override model's yaw with proprio[18] (true needle yaw).")
    ap.add_argument("--track-achieved", action="store_true",
                    help="Recompute target_xyz each step to track current achieved_goal.")
    ap.add_argument("--task-id-override", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    reg_ck = torch.load(args.reg_ckpt, map_location=device, weights_only=False)
    task_list = list(reg_ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=reg_ck["obs_dim"],
                                  num_tasks=len(task_list),
                                  hidden=reg_ck["hidden"],
                                  num_blocks=reg_ck.get("num_blocks", 2),
                                  dropout=reg_ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(reg_ck["model"])
    R_OBS = reg_ck["obs_dim"]
    query_task = args.task_id_override or args.task
    task_id_int = task_list.index(query_task) if query_task in task_list else 0

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def query(obs, step_k, prev_sub):
        prop = torch.from_numpy(_pad(obs["observation"], R_OBS)).unsqueeze(0).to(device)
        ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
        des = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
        ach_t = torch.from_numpy(ach).unsqueeze(0).to(device)
        des_t = torch.from_numpy(des).unsqueeze(0).to(device)
        sk = torch.tensor([step_k], device=device, dtype=torch.long)
        ps = torch.from_numpy(prev_sub.astype(np.float32)).unsqueeze(0).to(device)
        tid = torch.tensor([task_id_int], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(prop, ach_t, des_t, sk, ps, tid).squeeze(0).cpu().numpy()
        return dict(dxyz=out[0:3], yaw=float(out[3]), jaw_logit=float(out[4]),
                     done_p=float(1/(1+np.exp(-out[5]))),
                     feedback_p=float(1/(1+np.exp(-out[6]))))

    def generate_backward_plan(obs):
        """Emit subgoals in reverse order until done. Returns list of dicts
        in BACKWARD order — caller must reverse to get forward execution.
        Each element carries dxyz (relative to achieved at the moment it
        would be executed), yaw, jaw_sign, feedback.
        """
        prev_sub = np.zeros(5, dtype=np.float32)
        plan_bwd = []
        for step_k_bwd in range(args.max_subgoals):
            q = query(obs, step_k_bwd, prev_sub)
            jaw_sign = +0.5 if q["jaw_logit"] > 0 else -0.5
            feedback = "achieved" if q["feedback_p"] > 0.5 else "ee"
            plan_bwd.append(dict(
                dxyz=q["dxyz"], yaw=q["yaw"], jaw_sign=jaw_sign,
                feedback=feedback, done_p=q["done_p"], step_k_bwd=step_k_bwd,
            ))
            prev_sub = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2],
                                   q["yaw"], jaw_sign], dtype=np.float32)
            if q["done_p"] > 0.5: break
        return plan_bwd

    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        total = 0; success = False; sub_log = []; n_replans = 0

        while total < args.max_steps and not success:
            plan_bwd = generate_backward_plan(obs)
            plan_fwd = list(reversed(plan_bwd))
            steps_since_plan = 0
            need_replan = False

            for idx, sub in enumerate(plan_fwd):
                ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                des_now = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
                jaw_sign = sub["jaw_sign"]
                is_last = (idx == len(plan_fwd) - 1)
                # Backward's `feedback` flag is polluted by the training-label
                # coupling `feedback = done`. After reversing the plan the flag
                # lands in the wrong place (first-to-execute ends up with
                # feedback=achieved). Derive it from execution position instead:
                # only the FINAL subgoal tracks the object (transport step).
                feedback = "achieved" if is_last else "ee"
                if (not args.no_desired_goal_snap) and feedback == "achieved" and is_last:
                    target_xyz = des_now.astype(np.float32)
                else:
                    target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
                if args.task in ("NeedlePick", "PegTransfer"):
                    if args.oracle_yaw:
                        target_roll = float(_pad(obs["observation"], S)[18])
                    else:
                        target_roll = sub["yaw"]
                else:
                    target_roll = None
                prev_sub_exec = (np.array([plan_fwd[idx-1]["dxyz"][0], plan_fwd[idx-1]["dxyz"][1],
                                             plan_fwd[idx-1]["dxyz"][2], plan_fwd[idx-1]["yaw"],
                                             plan_fwd[idx-1]["jaw_sign"]], dtype=np.float32)
                                  if idx > 0 else np.zeros(5, dtype=np.float32))

                steps_this = 0; arrived = False; min_d = float("inf")
                while steps_this < args.max_steps_per_wp and total < args.max_steps:
                    v = _pad(obs["observation"], S)
                    if args.track_achieved and not ((not args.no_desired_goal_snap) and feedback == "achieved" and is_last):
                        ach_cur = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                        target_xyz = (ach_cur + sub["dxyz"]).astype(np.float32)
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
                    total += 1; steps_this += 1; steps_since_plan += 1
                    ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                                if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                    d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                    min_d = min(min_d, d_xyz)
                    roll_ok = target_roll is None or abs(dr) < args.roll_tol
                    if d_xyz < args.pos_tol and roll_ok:
                        arrived = True
                        is_grasp_event = (prev_sub_exec[4] > 0) and (jaw_sign < 0)
                        hold_n = args.grasp_hold_steps if is_grasp_event else args.hold_steps
                        hold_a = a.copy(); hold_a[3] = 0.0; hold_a[4] = jaw_sign
                        for _ in range(hold_n):
                            if total >= args.max_steps: break
                            obs, _, _, info = env.step(hold_a); total += 1; steps_since_plan += 1
                            if info.get("is_success"): success = True; break
                        break
                    if info.get("is_success"): success = True; break
                    if env_done or total >= args.max_steps: break
                    if args.replan_every_steps > 0 and steps_since_plan >= args.replan_every_steps:
                        need_replan = True; break

                sub_log.append(dict(idx=idx, arrived=arrived, min_d=round(min_d,4),
                                     steps=steps_this, jaw=jaw_sign, feedback=feedback,
                                     replan=need_replan))
                if success or total >= args.max_steps or need_replan: break

                if args.replan:
                    # Legacy per-subgoal replan flag (backward compat).
                    plan_bwd = generate_backward_plan(obs)
                    plan_fwd = list(reversed(plan_bwd))
                    if idx + 1 >= len(plan_fwd): break

            if need_replan and not success and total < args.max_steps:
                n_replans += 1
                continue
            break

        successes.append(success); step_counts.append(total)
        per_ep.append(dict(ep=i, success=success, steps=total,
                            plan_length=len(plan_fwd), subs=sub_log))
        print(f"  ep {i:2d} success={int(success)} plan_len={len(plan_fwd)} "
               f"steps={total}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== BACKWARD AR ({args.task}, replan={args.replan}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}  wallclock: {dt:.1f}s")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, success_rate=rate,
                         mean_steps=float(np.mean(step_counts)),
                         per_episode=per_ep), f, indent=2)


if __name__ == "__main__":
    main()

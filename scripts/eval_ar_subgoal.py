"""Eval an AutoregressiveSubgoal regressor with replan-on-failure.

Flow per episode:
  obs0 = env.reset()
  step_k = 0, prev_subgoal = zeros, done = False
  while not done and step_k < max_subgoals:
    subgoal = regressor(obs, ach, desired, step_k, prev_subgoal)
    pursue subgoal with PD+IQL actuator up to max_steps_per_wp steps
      - on timeout without arrival: regenerate by re-querying regressor with
        current obs (this is the "replan on failure"). Up to N retries.
    if regressor emitted done=True: break
    step_k += 1
    prev_subgoal = just-emitted subgoal

No hardcoded plan. No phase IDs. The model decides both what and when to stop.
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


def _device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _pad(v, S):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[0] < S: v = np.concatenate([v, np.zeros(S - v.shape[0], dtype=np.float32)])
    elif v.shape[0] > S: v = v[:S]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--reg-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--max-steps-per-wp", type=int, default=60)
    ap.add_argument("--max-subgoals", type=int, default=10,
                    help="Hard cap on plan length; learned `done` should fire earlier.")
    ap.add_argument("--regen-on-fail", type=int, default=2,
                    help="Retries per subgoal on failure-to-arrive. "
                         "Re-queries regressor with current obs each time.")
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--pos-tol", type=float, default=0.003,
                    help="Arrival tolerance for every subgoal (sub-cm).")
    ap.add_argument("--roll-tol", type=float, default=0.05)
    ap.add_argument("--hold-steps", type=int, default=5,
                    help="Hold the last action this long after arrival.")
    ap.add_argument("--grasp-hold-steps", type=int, default=15,
                    help="Extra hold steps when this subgoal opens→closes the jaws (grasp event).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--replan-every-steps", type=int, default=0,
                    help="If > 0, abort the current plan and re-query from "
                         "current obs every N env.step calls.")
    ap.add_argument("--force-last-feedback", action="store_true",
                    help="Override the model's feedback flag: use feedback="
                         "achieved only on the final subgoal (done_p > 0.5 OR "
                         "last-by-position), else feedback=ee. Controls for "
                         "the backward-eval feedback fix.")
    ap.add_argument("--no-desired-goal-snap", action="store_true",
                    help="Disable the 'snap target_xyz to desired_goal on the "
                         "final subgoal' shortcut. Instead always use the "
                         "model's predicted dxyz as the target. Exposes the "
                         "model's actual transport-prediction quality.")
    ap.add_argument("--oracle-yaw", action="store_true",
                    help="Override the model's predicted yaw with the true "
                         "needle yaw from proprio[18]. Isolates the effect of "
                         "yaw prediction quality on grasp success.")
    ap.add_argument("--track-achieved", action="store_true",
                    help="Recompute target_xyz = current_ach + dxyz at every "
                         "env step (not just at subgoal entry). Prevents "
                         "chasing stale targets when the object slides due to "
                         "gripper contact during approach.")
    ap.add_argument("--use-iql-actuator", action="store_true",
                    help="Use the IQL policy's output directly as the action, "
                         "without P-controller override. Tests whether the "
                         "learned actuator is competitive with the P-controller.")
    ap.add_argument("--task-id-override", type=str, default=None,
                    help="If set, query the regressor using this task's id "
                         "instead of args.task. For held-out zero-shot evals.")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=H).to(device).eval()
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
    print(f"loaded IQL (obs={S}) + AR subgoal (obs={R_OBS}, tasks={task_list})")
    query_task = args.task_id_override or args.task
    if query_task not in task_list:
        raise SystemExit(f"task {query_task} not in trained tasks {task_list}")
    task_id_int = task_list.index(query_task)
    if args.task_id_override:
        print(f"zero-shot: querying with task id of '{args.task_id_override}' instead of '{args.task}'")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def _query(obs, step_k, prev_sub):
        """One subgoal forward pass from the regressor."""
        prop = torch.from_numpy(_pad(obs["observation"], R_OBS)).unsqueeze(0).to(device)
        ach_raw = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
        des_raw = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
        ach  = torch.from_numpy(ach_raw).unsqueeze(0).to(device)
        des  = torch.from_numpy(des_raw).unsqueeze(0).to(device)
        sk   = torch.tensor([step_k], device=device, dtype=torch.long)
        psub = torch.from_numpy(prev_sub.astype(np.float32)).unsqueeze(0).to(device)
        tid  = torch.tensor([task_id_int], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(prop, ach, des, sk, psub, tid).squeeze(0).cpu().numpy()
        return dict(
            dxyz=out[0:3], yaw=float(out[3]), jaw=float(out[4]),
            done_p=float(1.0 / (1.0 + np.exp(-out[5]))),
            feedback_p=float(1.0 / (1.0 + np.exp(-out[6]))),
        )

    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        total = 0; success = False
        sub_log = []; n_replans = 0

        while total < args.max_steps and not success:
            step_k = 0
            prev_sub = np.zeros(5, dtype=np.float32)
            steps_since_plan = 0
            need_replan = False
            done_emitted = False

            while step_k < args.max_subgoals and total < args.max_steps and not need_replan:
                q = _query(obs, step_k, prev_sub)
                ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
                jaw_sign = +0.5 if q["jaw"] > 0 else -0.5
                if args.force_last_feedback:
                    feedback = "achieved" if q["done_p"] > 0.5 else "ee"
                else:
                    feedback = "achieved" if q["feedback_p"] > 0.5 else "ee"
                if (not args.no_desired_goal_snap) and feedback == "achieved" and q["done_p"] > 0.5:
                    target_xyz = des_now.astype(np.float32)
                else:
                    target_xyz = (ach_now + q["dxyz"]).astype(np.float32)
                if args.task in ("NeedlePick", "PegTransfer"):
                    if args.oracle_yaw:
                        target_roll = float(_pad(obs["observation"], S)[18])
                    else:
                        target_roll = q["yaw"]
                else:
                    target_roll = None

                arrived = False; min_d = float("inf"); steps_this = 0
                while steps_this < args.max_steps_per_wp and total < args.max_steps:
                    v = _pad(obs["observation"], S)
                    # Optionally update target_xyz to track the current object
                    # position so the gripper doesn't chase a stale target when
                    # the object has slid during approach.
                    if args.track_achieved and not ((not args.no_desired_goal_snap) and feedback == "achieved" and q["done_p"] > 0.5):
                        ach_cur = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                        target_xyz = (ach_cur + q["dxyz"]).astype(np.float32)
                    ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                               if feedback == "achieved" else v[:3])
                    g_vec = (target_xyz - ee_now).astype(np.float32)
                    s = torch.from_numpy(v).unsqueeze(0).to(device)
                    g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        a = pi.act(s, g).squeeze(0).cpu().numpy()
                    if not args.use_iql_actuator:
                        a[:3] = np.clip(args.pd_gain * g_vec, -1.0, 1.0)
                    if target_roll is not None:
                        cr = float(v[5])
                        dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
                        if not args.use_iql_actuator:
                            a[3] = 0.0 if abs(dr) < args.roll_tol else float(np.clip(args.pd_gain_roll * dr, -0.3, 0.3))
                    else:
                        dr = 0.0
                        if not args.use_iql_actuator:
                            a[3] = 0.0
                    if not args.use_iql_actuator:
                        a[4] = jaw_sign if abs(jaw_sign) > 0.1 else 0.0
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
                        is_grasp_event = (prev_sub[4] > 0) and (jaw_sign < 0)
                        hold_n = args.grasp_hold_steps if is_grasp_event else args.hold_steps
                        hold_a = a.copy(); hold_a[3] = 0.0
                        if abs(jaw_sign) > 0.1: hold_a[4] = jaw_sign
                        for _ in range(hold_n):
                            if total >= args.max_steps: break
                            obs, _, _, info = env.step(hold_a); total += 1; steps_since_plan += 1
                            if info.get("is_success"): success = True; break
                        break
                    if info.get("is_success"): success = True; break
                    if env_done or total >= args.max_steps: break
                    if args.replan_every_steps > 0 and steps_since_plan >= args.replan_every_steps:
                        need_replan = True; break

                sub_log.append(dict(k=step_k, arrived=arrived, min_d=round(min_d, 4),
                                     steps=steps_this, done_p=round(q["done_p"], 3),
                                     jaw=round(jaw_sign, 2), feedback=feedback,
                                     replan=need_replan))
                prev_sub = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2],
                                       q["yaw"], jaw_sign], dtype=np.float32)
                step_k += 1
                if q["done_p"] > 0.5: done_emitted = True; break
                if success or total >= args.max_steps: break

            if need_replan and not success and total < args.max_steps:
                n_replans += 1
                continue
            break  # plan finished normally or episode over

        successes.append(success); step_counts.append(total)
        per_ep.append(dict(ep=i, success=success, steps=total,
                             subgoals_emitted=step_k, n_replans=n_replans,
                             subs=sub_log))
        print(f"  ep {i:2d} success={int(success)} total={total} subs={step_k} "
               f"replans={n_replans}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== AUTOREGRESSIVE eval ({args.task}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}   wallclock: {dt:.1f}s")
    print(f"  mean subgoals emitted: {float(np.mean([e['subgoals_emitted'] for e in per_ep])):.1f}")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, success_rate=rate,
                         mean_steps=float(np.mean(step_counts)),
                         mean_subgoals=float(np.mean([e['subgoals_emitted'] for e in per_ep])),
                         per_episode=per_ep), f, indent=2)


if __name__ == "__main__":
    main()

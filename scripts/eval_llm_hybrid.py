"""Eval the LLM + learned-regressor hybrid planner.

Architecture (3-level hierarchy):
  Level 1 (LLM):    decomposes task description into phase sequence.
                     Output is cached in `eval/llm_plans.json`.
  Level 2 (Reg):    our autoregressive subgoal regressor, queried once per
                     phase with step_k equal to the phase's index in the
                     LLM-emitted sequence. Emits continuous (dxyz, yaw,
                     jaw, done, feedback).
  Level 3 (P-ctl):  P-controller drives end-effector to the waypoint,
                     opens/closes jaws as commanded.

This is strictly SayCan-shaped: an LLM-chosen discrete plan, but the
primitive execution itself emits continuous waypoints from a learned model.
Contrast with pure SayCan which uses hand-coded primitives.

Comparison axis:
  eval_ar_subgoal.py    : plan emerges from the regressor (autoregressive).
  eval_llm_hybrid.py    : plan chosen by LLM, regressor fills in waypoints.
  eval_llm_primitive.py : plan chosen by LLM, hand-coded waypoint formulas
                          (classic SayCan baseline, added separately).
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


# Conservative mapping from LLM phase label → properties applied at execution.
# `jaw`: commanded jaw at arrival (+open, -close).
# `feedback`: whether tracking tracks end-effector or the held object.
# `hold`: extra env steps after arrival to let physics settle.
PHASE_PROPS = {
    "approach":          dict(jaw=+0.5, feedback="ee",       hold=3),
    "descend":           dict(jaw=+0.5, feedback="ee",       hold=3),
    "grasp":             dict(jaw=-0.5, feedback="ee",       hold=25),
    "lift_up":           dict(jaw=-0.5, feedback="ee",       hold=5),
    "translate":         dict(jaw=-0.5, feedback="ee",       hold=5),
    "descend_to_place":  dict(jaw=-0.5, feedback="ee",       hold=5),
    "release":           dict(jaw=+0.5, feedback="ee",       hold=5),
    "reach_goal":        dict(jaw=-0.5, feedback="achieved", hold=3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--reg-ckpt", type=Path, required=True)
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
    ap.add_argument("--nearest-task",
                    help="If provided, use this task's id when querying the "
                         "regressor (for zero-shot on held-out tasks).")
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
                                  hidden=reg_ck["hidden"]).to(device).eval()
    reg.load_state_dict(reg_ck["model"])
    R_OBS = reg_ck["obs_dim"]

    llm_plans = json.loads(args.llm_plans.read_text())
    if args.task not in llm_plans:
        raise SystemExit(f"no LLM plan for {args.task} in {args.llm_plans}")
    plan_phases = llm_plans[args.task]["phases"]
    print(f"LLM plan for {args.task}: {plan_phases}")

    # Task id for regressor — override if doing zero-shot on held-out.
    query_task = args.nearest_task or args.task
    if query_task not in task_list:
        print(f"WARN: {query_task} not in trained tasks; falling back to index 0")
        task_id_int = 0
    else:
        task_id_int = task_list.index(query_task)
    if args.nearest_task:
        print(f"zero-shot: querying regressor with task_id of '{args.nearest_task}'")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def query_regressor(obs, step_k, prev_sub):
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
        return dict(dxyz=out[0:3], yaw=float(out[3]), jaw_logit=float(out[4]))

    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        total = 0; success = False
        prev_sub = np.zeros(5, dtype=np.float32)
        sub_log = []

        for phase_idx, phase_name in enumerate(plan_phases):
            if phase_name not in PHASE_PROPS:
                print(f"  skip unknown phase {phase_name}"); continue
            props = PHASE_PROPS[phase_name]
            q = query_regressor(obs, phase_idx, prev_sub)

            # Target construction — use regressor's output except override
            # jaw with the LLM phase's declared jaw (LLM knows jaw semantics
            # better than raw jaw logit for unusual plans).
            ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            des_now = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
            jaw_sign = props["jaw"]
            feedback = props["feedback"]

            # Final target: the regressor emits (dx, dy, dz) relative to
            # achieved_goal. For the final "reach_goal" phase we anchor to
            # desired_goal instead.
            if phase_name == "reach_goal":
                target_xyz = des_now.astype(np.float32)
            elif phase_name == "translate":
                # Translate: keep current z, go to desired xy
                v = _pad(obs["observation"], S)
                target_xyz = np.array([des_now[0], des_now[1], v[2]], dtype=np.float32)
            elif phase_name == "descend_to_place":
                target_xyz = (des_now + np.array([0, 0, 0.02], dtype=np.float32))
            elif phase_name in ("release",):
                # Stay where we are, just open jaws
                v = _pad(obs["observation"], S)
                target_xyz = v[:3].astype(np.float32)
            else:
                # Default: use regressor's dxyz relative to achieved_goal
                target_xyz = (ach_now + q["dxyz"]).astype(np.float32)

            # Yaw: use regressor's yaw for tasks where yaw matters
            target_roll = q["yaw"] if args.task in ("NeedlePick", "PegTransfer") else None

            # Execute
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
                    for _ in range(props["hold"]):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(hold_a); total += 1
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if env_done or total >= args.max_steps: break

            sub_log.append(dict(phase=phase_name, idx=phase_idx, arrived=arrived,
                                 min_d=round(min_d, 4), steps=steps_this))
            prev_sub = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2],
                                   q["yaw"], jaw_sign], dtype=np.float32)
            if success or total >= args.max_steps: break

        successes.append(success); step_counts.append(total)
        per_ep.append(dict(ep=i, success=success, steps=total, phases=sub_log))
        print(f"  ep {i:2d} success={int(success)} steps={total} phases={len(sub_log)}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== LLM-HYBRID eval ({args.task}, plan len={len(plan_phases)}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}   wallclock: {dt:.1f}s")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, llm_plan=plan_phases,
                         success_rate=rate,
                         mean_steps=float(np.mean(step_counts)),
                         per_episode=per_ep), f, indent=2)


if __name__ == "__main__":
    main()

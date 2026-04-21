"""Evaluate a BIDIRECTIONAL planner built from a forward AR regressor and a
backward AR regressor, with information-gain gating.

Per episode:
  1. Reset env.
  2. Build plan:
       fwd_list = []  # subgoals fwd_0 (near start), fwd_1, ...
       bwd_list = []  # subgoals bwd_0 (near goal), bwd_1, ... (emission order)
       while not (fwd_done AND bwd_done) and total_len < cap:
         Query both sides' next candidate from obs_init.
         Compute binary entropy of each side's done_p.
         Extend the side with HIGHER entropy (more uncertain → more info gain).
         Check meet condition on xyz of the new frontier subgoal.
     Stitch: plan = fwd_list + reverse(bwd_list).
  3. Execute each subgoal in forward order via the P-controller.

This is what "bidirectional" was supposed to be. Bisection (recursive midpoint)
was a different algorithm and failed.
"""
from __future__ import annotations
import argparse
import importlib
import json
import math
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


def _binary_entropy(p: float, eps: float = 1e-6) -> float:
    p = float(np.clip(p, eps, 1.0 - eps))
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def _load_regressor(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    task_list = list(ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=ck["obs_dim"],
                                 num_tasks=len(task_list),
                                 hidden=ck["hidden"],
                                 num_blocks=ck.get("num_blocks", 2),
                                 dropout=ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(ck["model"])
    return reg, task_list, ck["obs_dim"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--fwd-ckpt", type=Path, required=True)
    ap.add_argument("--bwd-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--max-plan-len", type=int, default=14,
                    help="Hard cap on total (fwd + bwd) subgoals.")
    ap.add_argument("--meet-threshold", type=float, default=0.01,
                    help="xyz distance below which two frontiers 'meet'.")
    ap.add_argument("--gate", choices=["entropy", "alternate", "fwd_first", "bwd_first", "precision"],
                    default="entropy",
                    help="Which side to extend. 'precision' = use forward for the "
                         "first bwd-split steps (loose-precision approach/grasp) "
                         "and backward for the remaining steps (tight-precision "
                         "transport).")
    ap.add_argument("--precision-bwd-steps", type=int, default=1,
                    help="For gate=precision: number of steps at the END of the "
                         "plan to take from the backward model.")
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--pos-tol", type=float, default=0.003)
    ap.add_argument("--roll-tol", type=float, default=0.05)
    ap.add_argument("--hold-steps", type=int, default=8)
    ap.add_argument("--grasp-hold-steps", type=int, default=25)
    ap.add_argument("--task-id-override", type=str, default=None)
    ap.add_argument("--replan-every-steps", type=int, default=0,
                    help="Rebuild the bidirectional plan from current obs every N env.step calls.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    fwd, fwd_tasks, FWD_OBS = _load_regressor(args.fwd_ckpt, device)
    bwd, bwd_tasks, BWD_OBS = _load_regressor(args.bwd_ckpt, device)
    if fwd_tasks != bwd_tasks:
        raise SystemExit(f"task lists differ: fwd={fwd_tasks} bwd={bwd_tasks}")
    task_list = fwd_tasks
    query_task = args.task_id_override or args.task
    task_id_int = task_list.index(query_task) if query_task in task_list else 0
    print(f"loaded fwd+bwd (tasks={task_list}), querying id={task_id_int} ({query_task})")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def _query(reg, R_OBS, obs_init, step_k, prev_sub):
        prop = torch.from_numpy(_pad(obs_init["observation"], R_OBS)).unsqueeze(0).to(device)
        ach = np.asarray(obs_init["achieved_goal"], dtype=np.float32)[:3]
        des = np.asarray(obs_init["desired_goal"],  dtype=np.float32)[:3]
        ach_t = torch.from_numpy(ach).unsqueeze(0).to(device)
        des_t = torch.from_numpy(des).unsqueeze(0).to(device)
        sk = torch.tensor([step_k], device=device, dtype=torch.long)
        ps = torch.from_numpy(prev_sub.astype(np.float32)).unsqueeze(0).to(device)
        tid = torch.tensor([task_id_int], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(prop, ach_t, des_t, sk, ps, tid).squeeze(0).cpu().numpy()
        return dict(
            dxyz=out[0:3].astype(np.float32), yaw=float(out[3]),
            jaw_sign=(+0.5 if out[4] > 0 else -0.5),
            done_p=float(1/(1+np.exp(-out[5]))),
            feedback=("achieved" if float(1/(1+np.exp(-out[6]))) > 0.5 else "ee"),
        )

    def _pack_prev(q):
        return np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2],
                          q["yaw"], q["jaw_sign"]], dtype=np.float32)

    def build_plan(obs_init):
        """Returns (plan_fwd_exec, meta). plan_fwd_exec is a list of subgoal
        dicts in FORWARD EXECUTION ORDER. meta logs gating decisions."""
        start_ach = np.asarray(obs_init["achieved_goal"], dtype=np.float32)[:3]

        # Precision mode is handled independently of the stitching loop.
        if args.gate == "precision":
            fwd_full = []
            fwd_prev = np.zeros(5, dtype=np.float32)
            for k in range(args.max_plan_len):
                q = _query(fwd, FWD_OBS, obs_init, k, fwd_prev)
                fwd_full.append(q); fwd_prev = _pack_prev(q)
                if q["done_p"] > 0.5: break
            bwd_head = []
            bwd_prev = np.zeros(5, dtype=np.float32)
            for b in range(args.precision_bwd_steps):
                q = _query(bwd, BWD_OBS, obs_init, b, bwd_prev)
                bwd_head.append(q); bwd_prev = _pack_prev(q)
                if q["done_p"] > 0.5 and b + 1 >= args.precision_bwd_steps: break
            M = min(args.precision_bwd_steps, len(fwd_full), len(bwd_head))
            plan = list(fwd_full[:-M]) + list(reversed(bwd_head[:M]))
            return plan, dict(n_fwd=len(fwd_full) - M, n_bwd=M,
                              decisions=[dict(mode="precision", M=M,
                                              fwd_full_len=len(fwd_full))],
                              start_ach=start_ach.tolist())

        fwd_list = []; bwd_list = []
        fwd_prev = np.zeros(5, dtype=np.float32)
        bwd_prev = np.zeros(5, dtype=np.float32)
        fwd_done = False; bwd_done = False
        decisions = []

        for it in range(args.max_plan_len):
            # Candidate next queries from BOTH sides.
            q_f = None if fwd_done else _query(fwd, FWD_OBS, obs_init, len(fwd_list), fwd_prev)
            q_b = None if bwd_done else _query(bwd, BWD_OBS, obs_init, len(bwd_list), bwd_prev)
            if q_f is None and q_b is None: break

            # Gating: pick which side to extend.
            if args.gate == "entropy":
                h_f = _binary_entropy(q_f["done_p"]) if q_f is not None else -1.0
                h_b = _binary_entropy(q_b["done_p"]) if q_b is not None else -1.0
                extend_fwd = (q_f is not None) and (h_f >= h_b or q_b is None)
            elif args.gate == "alternate":
                if q_f is None: extend_fwd = False
                elif q_b is None: extend_fwd = True
                else: extend_fwd = (it % 2 == 0)
            elif args.gate == "fwd_first":
                extend_fwd = (q_f is not None)
            else:  # bwd_first
                extend_fwd = (q_b is None)

            if extend_fwd:
                fwd_list.append(q_f); fwd_prev = _pack_prev(q_f)
                if q_f["done_p"] > 0.5: fwd_done = True
                decisions.append(dict(it=it, side="fwd", done_p=round(q_f["done_p"],3)))
            else:
                bwd_list.append(q_b); bwd_prev = _pack_prev(q_b)
                if q_b["done_p"] > 0.5: bwd_done = True
                decisions.append(dict(it=it, side="bwd", done_p=round(q_b["done_p"],3)))

            # Meet condition: compare absolute xyz of the two latest frontier
            # subgoals. Both dxyz are residuals from start_ach, so absolute
            # positions are directly comparable.
            if fwd_list and bwd_list:
                xf = start_ach + fwd_list[-1]["dxyz"]
                xb = start_ach + bwd_list[-1]["dxyz"]
                if float(np.linalg.norm(xf - xb)) < args.meet_threshold:
                    decisions.append(dict(it=it, side="MEET", gap=round(float(np.linalg.norm(xf-xb)),4)))
                    break
            if fwd_done and bwd_done: break

        # Default stitch (entropy/alternate/fwd_first/bwd_first):
        plan = list(fwd_list) + list(reversed(bwd_list))
        return plan, dict(n_fwd=len(fwd_list), n_bwd=len(bwd_list),
                          decisions=decisions, start_ach=start_ach.tolist())

    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        total = 0; success = False; sub_log = []; n_replans = 0
        last_meta = None

        while total < args.max_steps and not success:
            plan, meta = build_plan(obs)
            last_meta = meta
            steps_since_plan = 0
            need_replan = False
            if not plan: break

            for idx, sub in enumerate(plan):
                ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                des_now = np.asarray(obs["desired_goal"],  dtype=np.float32)[:3]
                jaw_sign = sub["jaw_sign"]
                is_last = (idx == len(plan) - 1)
                # Same feedback fix as backward eval: the backward-emitted
                # half of the plan has a label-coupled feedback bug. Derive
                # feedback from execution position instead.
                feedback = "achieved" if is_last else "ee"
                if feedback == "achieved" and is_last:
                    target_xyz = des_now.astype(np.float32)
                else:
                    target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
                target_roll = sub["yaw"] if args.task in ("NeedlePick", "PegTransfer") else None
                prev_jaw = plan[idx-1]["jaw_sign"] if idx > 0 else 0.5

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
                    total += 1; steps_this += 1; steps_since_plan += 1
                    ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                                if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                    d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                    min_d = min(min_d, d_xyz)
                    roll_ok = target_roll is None or abs(dr) < args.roll_tol
                    if d_xyz < args.pos_tol and roll_ok:
                        arrived = True
                        is_grasp_event = (prev_jaw > 0) and (jaw_sign < 0)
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

            if need_replan and not success and total < args.max_steps:
                n_replans += 1
                continue
            break

        successes.append(success); step_counts.append(total)
        per_ep.append(dict(ep=i, success=success, steps=total,
                            plan_len=len(plan) if plan else 0,
                            meta=last_meta, n_replans=n_replans, subs=sub_log))
        print(f"  ep {i:2d} success={int(success)} plan_len={len(plan) if plan else 0} "
               f"replans={n_replans} steps={total}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== BIDIRECTIONAL ({args.task}, gate={args.gate}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}  wallclock: {dt:.1f}s")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, success_rate=rate, gate=args.gate,
                         mean_steps=float(np.mean(step_counts)),
                         per_episode=per_ep), f, indent=2)


if __name__ == "__main__":
    main()

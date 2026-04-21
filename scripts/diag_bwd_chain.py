"""Ablation: compare backward emission with vs without prev_sub chain at inference.

If zeroing prev_sub recovers backward success, the regression is exposure bias.
Otherwise the issue is deeper (training distribution mismatch or a bug).
"""
from __future__ import annotations
import argparse, importlib, json, time
from pathlib import Path
import numpy as np, torch
from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


TASK_REGISTRY = {
    "NeedlePick":     ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve":  ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
    "PegTransfer":    ("surrol.tasks.peg_transfer_RL",     "PegTransferRL"),
}


def _pad(v, S):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[0] < S: v = np.concatenate([v, np.zeros(S-v.shape[0], dtype=np.float32)])
    return v[:S]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--bwd-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--max-subgoals", type=int, default=8)
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--pos-tol", type=float, default=0.003)
    ap.add_argument("--hold-steps", type=int, default=8)
    ap.add_argument("--grasp-hold-steps", type=int, default=25)
    ap.add_argument("--replan-every-steps", type=int, default=60)
    ap.add_argument("--chain", choices=["on","off"], default="off",
                    help="off = feed prev_sub=zeros at inference (ablation)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    ck = torch.load(args.bwd_ckpt, map_location=device, weights_only=False)
    task_list = list(ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=ck["obs_dim"], num_tasks=len(task_list),
                                 hidden=ck["hidden"],
                                 num_blocks=ck.get("num_blocks", 2),
                                 dropout=ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(ck["model"])
    R = ck["obs_dim"]
    tid = task_list.index(args.task) if args.task in task_list else 0

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def query(obs, step_k, prev_sub):
        prop = torch.from_numpy(_pad(obs["observation"], R)).unsqueeze(0).to(device)
        ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
        des = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
        ach_t = torch.from_numpy(ach).unsqueeze(0).to(device)
        des_t = torch.from_numpy(des).unsqueeze(0).to(device)
        sk = torch.tensor([step_k], device=device, dtype=torch.long)
        ps = torch.from_numpy(prev_sub.astype(np.float32)).unsqueeze(0).to(device)
        t = torch.tensor([tid], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(prop, ach_t, des_t, sk, ps, t).squeeze(0).cpu().numpy()
        return dict(dxyz=out[0:3], yaw=float(out[3]),
                     jaw_sign=(+0.5 if out[4] > 0 else -0.5),
                     done_p=float(1/(1+np.exp(-out[5]))),
                     feedback=("achieved" if float(1/(1+np.exp(-out[6]))) > 0.5 else "ee"))

    def gen_plan(obs):
        plan_bwd = []
        prev = np.zeros(5, dtype=np.float32)
        for b in range(args.max_subgoals):
            q = query(obs, b, prev if args.chain == "on" else np.zeros(5, dtype=np.float32))
            plan_bwd.append(q)
            prev = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2], q["yaw"], q["jaw_sign"]],
                             dtype=np.float32)
            if q["done_p"] > 0.5: break
        return list(reversed(plan_bwd))

    successes = []; step_counts = []
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        total = 0; success = False
        while total < args.max_steps and not success:
            plan = gen_plan(obs)
            steps_since_plan = 0; need_replan = False
            for idx, sub in enumerate(plan):
                ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
                jaw_sign = sub["jaw_sign"]; feedback = sub["feedback"]
                is_last = (idx == len(plan) - 1)
                if feedback == "achieved" and is_last:
                    target_xyz = des_now.astype(np.float32)
                else:
                    target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
                target_roll = sub["yaw"] if args.task in ("NeedlePick", "PegTransfer") else None
                prev_jaw = plan[idx-1]["jaw_sign"] if idx > 0 else 0.5
                arrived = False; steps_this = 0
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
                        cr = float(v[5]); dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
                        a[3] = 0.0 if abs(dr) < 0.05 else float(np.clip(args.pd_gain_roll * dr, -0.3, 0.3))
                    else:
                        dr = 0.0; a[3] = 0.0
                    a[4] = jaw_sign
                    a = np.clip(a, -1.0, 1.0)
                    obs, _, env_done, info = env.step(a)
                    total += 1; steps_this += 1; steps_since_plan += 1
                    ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                                if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                    d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                    roll_ok = target_roll is None or abs(dr) < 0.05
                    if d_xyz < args.pos_tol and roll_ok:
                        arrived = True
                        is_grasp = (prev_jaw > 0) and (jaw_sign < 0)
                        hold_n = args.grasp_hold_steps if is_grasp else args.hold_steps
                        hold_a = a.copy(); hold_a[3] = 0.0; hold_a[4] = jaw_sign
                        for _ in range(hold_n):
                            if total >= args.max_steps: break
                            obs, _, _, info = env.step(hold_a); total += 1
                            if info.get("is_success"): success = True; break
                        break
                    if info.get("is_success"): success = True; break
                    if env_done or total >= args.max_steps: break
                    if args.replan_every_steps > 0 and steps_since_plan >= args.replan_every_steps:
                        need_replan = True; break
                if success or total >= args.max_steps or need_replan: break
            if need_replan and not success and total < args.max_steps: continue
            break
        successes.append(success); step_counts.append(total)
        print(f"  ep {i:2d} success={int(success)} steps={total}", flush=True)
    rate = float(np.mean(successes))
    print(f"\n=== BACKWARD chain={args.chain} ({args.task}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(task=args.task, success_rate=rate, chain=args.chain), f, indent=2)


if __name__ == "__main__":
    main()

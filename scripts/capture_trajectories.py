"""Capture per-step gripper trajectories for fwd and bwd planners, same seed.

Saves side-by-side plots:
  - Top-down (X vs Y): trajectory of gripper, subgoal targets as markers.
  - Side (X vs Z): same.
Useful for visualizing WHY backward succeeds and forward fails (or vice versa)
on specific episodes.
"""
from __future__ import annotations
import argparse, importlib, json, time
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def _load_reg(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    task_list = list(ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=ck["obs_dim"], num_tasks=len(task_list),
                                 hidden=ck["hidden"],
                                 num_blocks=ck.get("num_blocks", 2),
                                 dropout=ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(ck["model"])
    return reg, task_list, ck["obs_dim"]


def run_episode(direction: str, env, pi, reg, R, S, tid, seed,
                 max_steps=400, max_steps_per_wp=80, replan_every=60,
                 pd_gain=15.0, pd_gain_roll=3.0, pos_tol=0.003,
                 hold_steps=8, grasp_hold_steps=25, use_roll=False):
    """Returns dict of: gripper_xyz_per_step, subgoals_per_replan, success."""
    device = next(reg.parameters()).device
    np.random.seed(seed); obs = env.reset()
    gripper_xyz = []  # (step, xyz)
    achieved_xyz = []
    subgoal_targets = []  # (step, xyz, jaw_sign, source)

    def query(ob, step_k, prev):
        prop = torch.from_numpy(_pad(ob["observation"], R)).unsqueeze(0).to(device)
        ach = np.asarray(ob["achieved_goal"], dtype=np.float32)[:3]
        des = np.asarray(ob["desired_goal"], dtype=np.float32)[:3]
        ach_t = torch.from_numpy(ach).unsqueeze(0).to(device)
        des_t = torch.from_numpy(des).unsqueeze(0).to(device)
        sk = torch.tensor([step_k], device=device, dtype=torch.long)
        ps = torch.from_numpy(prev.astype(np.float32)).unsqueeze(0).to(device)
        t = torch.tensor([tid], device=device, dtype=torch.long)
        with torch.no_grad():
            o = reg(prop, ach_t, des_t, sk, ps, t).squeeze(0).cpu().numpy()
        return dict(dxyz=o[:3], yaw=float(o[3]),
                     jaw_sign=(+0.5 if o[4] > 0 else -0.5),
                     done_p=float(1/(1+np.exp(-o[5]))))

    total = 0; success = False
    while total < max_steps and not success:
        # Build plan
        plan = []
        if direction == "fwd":
            prev = np.zeros(5, dtype=np.float32)
            for k in range(10):
                q = query(obs, k, prev); plan.append(q)
                prev = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2], q["yaw"], q["jaw_sign"]])
                if q["done_p"] > 0.5: break
        else:  # bwd
            prev = np.zeros(5, dtype=np.float32)
            bwd_emit = []
            for b in range(10):
                q = query(obs, b, prev); bwd_emit.append(q)
                prev = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2], q["yaw"], q["jaw_sign"]])
                if q["done_p"] > 0.5: break
            plan = list(reversed(bwd_emit))

        ach0 = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
        for idx, sub in enumerate(plan):
            is_last = idx == len(plan) - 1
            ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
            jaw_sign = sub["jaw_sign"]
            feedback = "achieved" if (direction == "bwd" and is_last) or \
                       (direction == "fwd" and is_last) else "ee"
            if feedback == "achieved" and is_last:
                target_xyz = des_now.astype(np.float32)
            else:
                target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
            target_roll = sub["yaw"] if use_roll else None
            subgoal_targets.append(dict(step=total, xyz=target_xyz.tolist(),
                                         jaw=jaw_sign, is_last=is_last))

            steps_this = 0; arrived = False; min_d = float("inf")
            steps_in_plan = 0
            while steps_this < max_steps_per_wp and total < max_steps:
                v = _pad(obs["observation"], S)
                ee_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3] if feedback == "achieved" else v[:3]
                g_vec = (target_xyz - ee_now).astype(np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                a[:3] = np.clip(pd_gain * g_vec, -1.0, 1.0)
                if target_roll is not None:
                    cr = float(v[5]); dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
                    a[3] = 0.0 if abs(dr) < 0.05 else float(np.clip(pd_gain_roll * dr, -0.3, 0.3))
                else:
                    dr = 0.0; a[3] = 0.0
                a[4] = jaw_sign
                a = np.clip(a, -1.0, 1.0)
                obs, _, env_done, info = env.step(a)
                total += 1; steps_this += 1; steps_in_plan += 1
                gripper_xyz.append(_pad(obs["observation"], S)[:3].tolist())
                achieved_xyz.append(np.asarray(obs["achieved_goal"], dtype=np.float32)[:3].tolist())
                d_xyz = float(np.linalg.norm(
                    (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3] if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                    - target_xyz))
                min_d = min(min_d, d_xyz)
                roll_ok = target_roll is None or abs(dr) < 0.05
                if d_xyz < pos_tol and roll_ok:
                    arrived = True
                    hold_n = grasp_hold_steps if jaw_sign < 0 else hold_steps
                    ha = a.copy(); ha[3] = 0.0; ha[4] = jaw_sign
                    for _ in range(hold_n):
                        if total >= max_steps: break
                        obs, _, _, info = env.step(ha); total += 1
                        gripper_xyz.append(_pad(obs["observation"], S)[:3].tolist())
                        achieved_xyz.append(np.asarray(obs["achieved_goal"], dtype=np.float32)[:3].tolist())
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if env_done or total >= max_steps: break
                if replan_every > 0 and steps_in_plan >= replan_every:
                    break
            if success or total >= max_steps: break
            if replan_every > 0 and steps_in_plan >= replan_every: break  # force replan
        else:
            break  # plan finished without replan → episode done
        # loop again to replan

    return dict(
        gripper_xyz=np.array(gripper_xyz),
        achieved_xyz=np.array(achieved_xyz),
        subgoal_targets=subgoal_targets,
        success=success,
        desired_goal=np.asarray(obs["desired_goal"], dtype=np.float32)[:3],
        ach_init=ach0,
    )


def plot_episode(out_path, task, seed, fwd_run, bwd_run):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for col, (run, label, color) in enumerate([(fwd_run, "Forward", "C0"),
                                                  (bwd_run, "Backward", "C1")]):
        gr = run["gripper_xyz"]; ach = run["achieved_xyz"]
        tgts = run["subgoal_targets"]
        des = run["desired_goal"]; ach0 = run["ach_init"]
        succ = "✓" if run["success"] else "✗"

        # Top-down (x,y)
        ax = axes[0, col]
        ax.plot(gr[:, 0], gr[:, 1], '-', color=color, alpha=0.6, label='gripper')
        ax.plot(ach[:, 0], ach[:, 1], '--', color=color, alpha=0.4, label='object')
        for sg in tgts:
            ax.scatter(sg["xyz"][0], sg["xyz"][1],
                        marker='^' if sg["jaw"] > 0 else 'v',
                        s=80, facecolors='none', edgecolors='red', linewidths=1.2)
        ax.scatter(ach0[0], ach0[1], marker='o', s=100, c='black', label='ach_init')
        ax.scatter(des[0], des[1], marker='*', s=200, c='green', label='desired_goal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.set_title(f"{label} top-down  {succ}")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # Side (x,z)
        ax = axes[1, col]
        ax.plot(gr[:, 0], gr[:, 2], '-', color=color, alpha=0.6, label='gripper')
        ax.plot(ach[:, 0], ach[:, 2], '--', color=color, alpha=0.4, label='object')
        for sg in tgts:
            ax.scatter(sg["xyz"][0], sg["xyz"][2],
                        marker='^' if sg["jaw"] > 0 else 'v',
                        s=80, facecolors='none', edgecolors='red', linewidths=1.2)
        ax.scatter(ach0[0], ach0[2], marker='o', s=100, c='black')
        ax.scatter(des[0], des[2], marker='*', s=200, c='green')
        ax.set_xlabel('x'); ax.set_ylabel('z')
        ax.set_title(f"{label} side view  {succ}")
        ax.grid(alpha=0.3)

    fig.suptitle(f"{task} seed={seed}", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--iql-ckpt", type=Path, required=True)
    ap.add_argument("--fwd-ckpt", type=Path, required=True)
    ap.add_argument("--bwd-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--replan-every", type=int, default=60)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    fwd, ftasks, FR = _load_reg(args.fwd_ckpt, device)
    bwd, btasks, BR = _load_reg(args.bwd_ckpt, device)
    tid = ftasks.index(args.task)

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    use_roll = args.task in ("NeedlePick", "PegTransfer")

    for seed in args.seeds:
        print(f"seed {seed}: fwd")
        fwd_run = run_episode("fwd", env, pi, fwd, FR, S, tid, seed,
                               replan_every=args.replan_every, use_roll=use_roll)
        print(f"  succ={fwd_run['success']} steps={len(fwd_run['gripper_xyz'])}")
        print(f"seed {seed}: bwd")
        bwd_run = run_episode("bwd", env, pi, bwd, BR, S, tid, seed,
                               replan_every=args.replan_every, use_roll=use_roll)
        print(f"  succ={bwd_run['success']} steps={len(bwd_run['gripper_xyz'])}")
        out_path = args.out_dir / f"{args.task}_seed{seed}.png"
        plot_episode(out_path, args.task, seed, fwd_run, bwd_run)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()

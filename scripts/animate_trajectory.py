"""Render an animated GIF of an eval episode.

Runs one episode with the specified planner, records per-step gripper and
object positions plus subgoal targets, and produces a matplotlib animation
showing top-down and side views.
"""
from __future__ import annotations
import argparse, importlib
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


TASK_REGISTRY = {
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
    "PegTransfer":   ("surrol.tasks.peg_transfer_RL",     "PegTransferRL"),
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


def run_and_record(task, direction, iql_ckpt, reg_ckpt, seed,
                    max_steps=250, replan_every=60, use_snap=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iql_ck = torch.load(iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    reg, task_list, R = _load_reg(reg_ckpt, device)
    tid = task_list.index(task)

    mod, cls = TASK_REGISTRY[task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    np.random.seed(seed); obs = env.reset()

    def query(step_k, prev_sub):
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
        return dict(dxyz=out[:3], yaw=float(out[3]),
                     jaw_sign=(+0.5 if out[4] > 0 else -0.5),
                     done_p=float(1/(1+np.exp(-out[5]))),
                     feedback=("achieved" if float(1/(1+np.exp(-out[6]))) > 0.5 else "ee"))

    def build_plan():
        plan = []; prev = np.zeros(5, dtype=np.float32)
        if direction == "fwd":
            for k in range(10):
                q = query(k, prev); plan.append(q)
                prev = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2], q["yaw"], q["jaw_sign"]])
                if q["done_p"] > 0.5: break
        else:
            bwd = []
            for b in range(10):
                q = query(b, prev); bwd.append(q)
                prev = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2], q["yaw"], q["jaw_sign"]])
                if q["done_p"] > 0.5: break
            plan = list(reversed(bwd))
        return plan

    use_roll = task in ("NeedlePick", "PegTransfer")
    gripper_traj = [obs["observation"][:3].tolist()]
    object_traj = [obs["achieved_goal"][:3].tolist()]
    subgoal_targets = []  # (step_at_entry, xyz, jaw_sign)
    total = 0; success = False

    while total < max_steps and not success:
        plan = build_plan()
        steps_since_plan = 0; need_replan = False
        for idx, sub in enumerate(plan):
            is_last = idx == len(plan) - 1
            ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
            jaw_sign = sub["jaw_sign"]
            if direction == "bwd":
                feedback = "achieved" if is_last else "ee"
            else:
                feedback = sub["feedback"]
            if use_snap and feedback == "achieved" and is_last:
                target_xyz = des_now.astype(np.float32)
            else:
                target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
            target_roll = sub["yaw"] if use_roll else None
            subgoal_targets.append((total, target_xyz.tolist(), jaw_sign))

            steps_this = 0; arrived = False
            while steps_this < 80 and total < max_steps:
                v = _pad(obs["observation"], S)
                ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                           if feedback == "achieved" else v[:3])
                g_vec = (target_xyz - ee_now).astype(np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                a[:3] = np.clip(15.0 * g_vec, -1.0, 1.0)
                if target_roll is not None:
                    cr = float(v[5]); dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
                    a[3] = 0.0 if abs(dr) < 0.05 else float(np.clip(3.0 * dr, -0.3, 0.3))
                else:
                    dr = 0.0; a[3] = 0.0
                a[4] = jaw_sign
                a = np.clip(a, -1.0, 1.0)
                obs, _, env_done, info = env.step(a)
                total += 1; steps_this += 1; steps_since_plan += 1
                gripper_traj.append(_pad(obs["observation"], S)[:3].tolist())
                object_traj.append(np.asarray(obs["achieved_goal"], dtype=np.float32)[:3].tolist())
                ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                            if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                roll_ok = target_roll is None or abs(dr) < 0.05
                if d_xyz < 0.003 and roll_ok:
                    arrived = True
                    ha = a.copy(); ha[3] = 0.0; ha[4] = jaw_sign
                    for _ in range(40 if jaw_sign < 0 else 10):
                        if total >= max_steps: break
                        obs, _, _, info = env.step(ha); total += 1
                        gripper_traj.append(_pad(obs["observation"], S)[:3].tolist())
                        object_traj.append(np.asarray(obs["achieved_goal"], dtype=np.float32)[:3].tolist())
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if env_done or total >= max_steps: break
                if replan_every > 0 and steps_since_plan >= replan_every:
                    need_replan = True; break
            if success or total >= max_steps: break
            if need_replan: break
        if need_replan and not success:
            need_replan = False; continue
        break

    return dict(
        gripper=np.array(gripper_traj),
        obj=np.array(object_traj),
        subgoals=subgoal_targets,
        desired_goal=np.asarray(obs["desired_goal"], dtype=np.float32)[:3],
        success=success, steps=total,
    )


def animate_gif(run, task, direction, seed, out_path, fps=15, stride=2):
    gr = run["gripper"]; obj = run["obj"]; sgs = run["subgoals"]
    des = run["desired_goal"]
    N = len(gr)
    idxs = list(range(0, N, stride))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    all_xy = np.concatenate([gr[:, :2], obj[:, :2], np.array([s[1][:2] for s in sgs])], axis=0)
    all_xz = np.concatenate([gr[:, [0,2]], obj[:, [0,2]], np.array([[s[1][0], s[1][2]] for s in sgs])], axis=0)
    pad = 0.03
    x_min, x_max = all_xy[:,0].min()-pad, all_xy[:,0].max()+pad
    y_min, y_max = all_xy[:,1].min()-pad, all_xy[:,1].max()+pad
    z_min, z_max = all_xz[:,1].min()-pad, all_xz[:,1].max()+pad

    title_color = "green" if run["success"] else "red"
    label = "✓ SUCCESS" if run["success"] else "✗ FAILURE"
    fig.suptitle(f"{direction.upper()}  {task}  seed={seed}  steps={run['steps']}  [{label}]",
                  color=title_color, fontweight="bold", fontsize=13)

    gline1, = ax1.plot([], [], 'b-', alpha=0.6, lw=1.2, label='gripper')
    oline1, = ax1.plot([], [], 'orange', alpha=0.5, lw=1.2, label='object')
    gpt1, = ax1.plot([], [], 'bo', markersize=8)
    opt1, = ax1.plot([], [], 'o', color='orange', markersize=8)
    ax1.plot(des[0], des[1], 'g*', markersize=18, label='desired_goal')
    ax1.set_xlim(x_min, x_max); ax1.set_ylim(y_min, y_max)
    ax1.set_aspect('equal'); ax1.grid(alpha=0.3)
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_title("top-down (x,y)")
    sg_artists_1 = []

    gline2, = ax2.plot([], [], 'b-', alpha=0.6, lw=1.2, label='gripper')
    oline2, = ax2.plot([], [], 'orange', alpha=0.5, lw=1.2, label='object')
    gpt2, = ax2.plot([], [], 'bo', markersize=8)
    opt2, = ax2.plot([], [], 'o', color='orange', markersize=8)
    ax2.plot(des[0], des[2], 'g*', markersize=18, label='desired_goal')
    ax2.set_xlim(x_min, x_max); ax2.set_ylim(z_min, z_max)
    ax2.grid(alpha=0.3); ax2.legend(loc='upper right', fontsize=8)
    ax2.set_xlabel("x"); ax2.set_ylabel("z"); ax2.set_title("side (x,z)")
    sg_artists_2 = []

    def init():
        for ln in [gline1, oline1, gline2, oline2]: ln.set_data([], [])
        for pt in [gpt1, opt1, gpt2, opt2]: pt.set_data([], [])
        return gline1, oline1, gpt1, opt1, gline2, oline2, gpt2, opt2

    def update(i):
        t = idxs[i]
        gline1.set_data(gr[:t+1, 0], gr[:t+1, 1])
        oline1.set_data(obj[:t+1, 0], obj[:t+1, 1])
        gpt1.set_data([gr[t, 0]], [gr[t, 1]])
        opt1.set_data([obj[t, 0]], [obj[t, 1]])
        gline2.set_data(gr[:t+1, 0], gr[:t+1, 2])
        oline2.set_data(obj[:t+1, 0], obj[:t+1, 2])
        gpt2.set_data([gr[t, 0]], [gr[t, 2]])
        opt2.set_data([obj[t, 0]], [obj[t, 2]])
        # draw subgoal markers that have been emitted by step t
        for a in sg_artists_1: a.remove()
        sg_artists_1.clear()
        for a in sg_artists_2: a.remove()
        sg_artists_2.clear()
        for (step_at, xyz, jaw) in sgs:
            if step_at <= t:
                marker = '^' if jaw > 0 else 'v'
                m1 = ax1.scatter(xyz[0], xyz[1], marker=marker, s=120,
                                  facecolors='none', edgecolors='red', linewidths=1.4)
                m2 = ax2.scatter(xyz[0], xyz[2], marker=marker, s=120,
                                  facecolors='none', edgecolors='red', linewidths=1.4)
                sg_artists_1.append(m1); sg_artists_2.append(m2)
        return gline1, oline1, gpt1, opt1, gline2, oline2, gpt2, opt2

    ani = FuncAnimation(fig, update, frames=len(idxs), init_func=init, interval=1000/fps, blit=False)
    writer = PillowWriter(fps=fps)
    ani.save(out_path, writer=writer, dpi=80)
    plt.close(fig)
    print(f"wrote {out_path} ({len(idxs)} frames at {fps} fps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="NeedlePick")
    ap.add_argument("--direction", choices=["fwd","bwd"], default="fwd")
    ap.add_argument("--iql-ckpt", type=Path, default=Path("checkpoints/iql/pick_v2_rel/iql.pt"))
    ap.add_argument("--reg-ckpt", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--replan-every", type=int, default=60)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--no-snap", action="store_true")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"running {args.direction} {args.task} seed={args.seed}...")
    run = run_and_record(args.task, args.direction, args.iql_ckpt, args.reg_ckpt,
                          args.seed, args.max_steps, args.replan_every, use_snap=not args.no_snap)
    print(f"  success={run['success']}  steps={run['steps']}  traj_len={len(run['gripper'])}")
    animate_gif(run, args.task, args.direction, args.seed, args.out,
                 fps=args.fps, stride=args.stride)


if __name__ == "__main__":
    main()

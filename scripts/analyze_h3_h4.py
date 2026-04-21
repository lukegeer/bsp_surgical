"""H3+H4: capture trajectories and analyze needle-slide and approach-trajectory shape."""
from __future__ import annotations
import argparse, importlib, json, math
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


TASK_REGISTRY = {
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
}


def _pad(v, S):
    v = np.asarray(v, dtype=np.float32)
    if v.shape[0] < S: v = np.concatenate([v, np.zeros(S-v.shape[0], dtype=np.float32)])
    return v[:S]


def _load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    task_list = list(ck["task_list"])
    reg = AutoregressiveSubgoal(proprio_dim=ck["obs_dim"], num_tasks=len(task_list),
                                 hidden=ck["hidden"],
                                 num_blocks=ck.get("num_blocks", 2),
                                 dropout=ck.get("dropout", 0.0)).to(device).eval()
    reg.load_state_dict(ck["model"])
    return reg, task_list, ck["obs_dim"]


def run_record(task, direction, iql_ckpt, reg_ckpt, seed, pd_gain=5.0,
               max_steps=300, replan_every=60):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iql_ck = torch.load(iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])
    reg, task_list, R = _load(reg_ckpt, device)
    tid = task_list.index(task)

    mod, cls = TASK_REGISTRY[task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    np.random.seed(seed); obs = env.reset()

    def query(step_k, prev_sub):
        prop = torch.from_numpy(_pad(obs["observation"], R)).unsqueeze(0).to(device)
        ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
        des = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
        sk = torch.tensor([step_k], device=device, dtype=torch.long)
        ps = torch.from_numpy(prev_sub.astype(np.float32)).unsqueeze(0).to(device)
        t = torch.tensor([tid], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(torch.from_numpy(_pad(obs["observation"], R)).unsqueeze(0).to(device),
                       torch.from_numpy(ach).unsqueeze(0).to(device),
                       torch.from_numpy(des).unsqueeze(0).to(device), sk, ps, t).squeeze(0).cpu().numpy()
        return dict(dxyz=out[:3], yaw=float(out[3]),
                     jaw_sign=(+0.5 if out[4] > 0 else -0.5),
                     done_p=float(1/(1+np.exp(-out[5]))))

    # build initial plan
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
    gripper_traj = [_pad(obs["observation"], S)[:3].tolist()]
    object_traj = [np.asarray(obs["achieved_goal"], dtype=np.float32)[:3].tolist()]
    subgoal_ids = [0]  # idx of active subgoal at this step
    jaw_seq = [None]
    total = 0; success = False
    while total < max_steps and not success:
        plan = build_plan()
        steps_since_plan = 0; need_replan = False
        for idx, sub in enumerate(plan):
            is_last = idx == len(plan) - 1
            ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
            jaw_sign = sub["jaw_sign"]
            feedback = "achieved" if (direction == "bwd" and is_last) or (direction == "fwd" and is_last) else "ee"
            if feedback == "achieved" and is_last:
                target_xyz = des_now.astype(np.float32)
            else:
                target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
            target_roll = sub["yaw"] if use_roll else None

            steps_this = 0
            while steps_this < 80 and total < max_steps:
                v = _pad(obs["observation"], S)
                ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                           if feedback == "achieved" else v[:3])
                g_vec = (target_xyz - ee_now).astype(np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                a[:3] = np.clip(pd_gain * g_vec, -1.0, 1.0)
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
                subgoal_ids.append(idx); jaw_seq.append(jaw_sign)
                ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                            if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                roll_ok = target_roll is None or abs(dr) < 0.05
                if d_xyz < 0.003 and roll_ok:
                    ha = a.copy(); ha[3] = 0.0; ha[4] = jaw_sign
                    for _ in range(40 if jaw_sign < 0 else 10):
                        if total >= max_steps: break
                        obs, _, _, info = env.step(ha); total += 1
                        gripper_traj.append(_pad(obs["observation"], S)[:3].tolist())
                        object_traj.append(np.asarray(obs["achieved_goal"], dtype=np.float32)[:3].tolist())
                        subgoal_ids.append(idx); jaw_seq.append(jaw_sign)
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

    return dict(gripper=np.array(gripper_traj), object=np.array(object_traj),
                 subgoal_ids=np.array(subgoal_ids), jaw=jaw_seq,
                 success=success, steps=total,
                 desired_goal=np.asarray(obs["desired_goal"], dtype=np.float32)[:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("eval/hypotheses"))
    ap.add_argument("--task", default="NeedlePick")
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--pd-gain", type=float, default=5.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    FWD = Path("checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt")
    BWD = Path("checkpoints/ar_subgoal/v11_bwd_dense/ar_subgoal.pt")
    IQL = Path("checkpoints/iql/pick_v2_rel/iql.pt")

    # Run N seeds for each direction
    runs = {"fwd": [], "bwd": []}
    for seed in range(args.n_seeds):
        for dir_ in ["fwd", "bwd"]:
            ck = FWD if dir_ == "fwd" else BWD
            r = run_record(args.task, dir_, IQL, ck, seed, pd_gain=args.pd_gain)
            runs[dir_].append(r)
            print(f"  seed {seed:2d} {dir_} success={r['success']} steps={r['steps']}")

    # ---- H3: needle slide during approach phase (subgoal_ids == 0 is approach) ----
    print(f"\n=== H3: needle slide during approach phase ({args.task}, n={args.n_seeds}) ===")
    slides = {"fwd": [], "bwd": []}
    for dir_ in ["fwd", "bwd"]:
        for r in runs[dir_]:
            # approach phase = steps where subgoal_ids == 0
            mask = (r["subgoal_ids"] == 0)
            if mask.sum() < 2: continue
            obj = r["object"][mask]
            slide_xy = float(np.linalg.norm(obj[-1, :2] - obj[0, :2]))
            slides[dir_].append(slide_xy)
    for dir_ in ["fwd", "bwd"]:
        if slides[dir_]:
            s = np.array(slides[dir_])
            print(f"  {dir_}: mean slide = {s.mean()*1000:.1f}mm   median = {np.median(s)*1000:.1f}mm   max = {s.max()*1000:.1f}mm")

    # ---- H4: approach trajectory shape (z vs xy dominance) ----
    print(f"\n=== H4: approach trajectory shape ({args.task}, n={args.n_seeds}) ===")
    z_dominance = {"fwd": [], "bwd": []}  # fraction of path in z direction
    for dir_ in ["fwd", "bwd"]:
        for r in runs[dir_]:
            mask = (r["subgoal_ids"] == 0)
            if mask.sum() < 2: continue
            gr = r["gripper"][mask]
            dx = np.diff(gr[:, 0]); dy = np.diff(gr[:, 1]); dz = np.diff(gr[:, 2])
            total_path = np.sqrt(dx**2 + dy**2 + dz**2).sum()
            z_path = np.abs(dz).sum()
            xy_path = np.sqrt(dx**2 + dy**2).sum()
            if total_path > 0:
                z_dominance[dir_].append(z_path / total_path)
    for dir_ in ["fwd", "bwd"]:
        if z_dominance[dir_]:
            z = np.array(z_dominance[dir_])
            print(f"  {dir_}: z-path fraction = {z.mean():.2f}  (1.0 = pure vertical, 0.0 = pure horizontal)")

    # ---- Plot slide and z-dominance comparison ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for dir_, color in [("fwd", "C0"), ("bwd", "C1")]:
        if slides[dir_]:
            ax1.hist(np.array(slides[dir_])*1000, bins=15, alpha=0.6, color=color,
                      label=f"{dir_} (μ={np.mean(slides[dir_])*1000:.1f}mm)")
    ax1.set_xlabel("needle xy-slide during approach (mm)")
    ax1.set_ylabel("episodes"); ax1.set_title("H3: needle slide")
    ax1.legend(); ax1.grid(alpha=0.3)

    for dir_, color in [("fwd", "C0"), ("bwd", "C1")]:
        if z_dominance[dir_]:
            ax2.hist(z_dominance[dir_], bins=15, alpha=0.6, color=color,
                      label=f"{dir_} (μ={np.mean(z_dominance[dir_]):.2f})")
    ax2.set_xlabel("z-path / total path during approach")
    ax2.set_ylabel("episodes"); ax2.set_title("H4: z-dominance")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle(f"H3 + H4 on {args.task} (pd_gain={args.pd_gain}, n={args.n_seeds} seeds)")
    fig.tight_layout()
    fig.savefig(args.out_dir / f"H3_H4_{args.task}.png", dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f"\nwrote {args.out_dir / f'H3_H4_{args.task}.png'}")


if __name__ == "__main__":
    main()

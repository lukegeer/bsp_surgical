"""Trace grasp contact: at each step log gripper xyz, needle xyz, their distance,
gripper yaw vs needle yaw, and jaw state. Pinpoints why the grasp physically
fails when the model's trajectory seems correct.
"""
from __future__ import annotations
import argparse, importlib
from pathlib import Path
import numpy as np, torch

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


TASK_REGISTRY = {"NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL")}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--reg-ckpt", type=Path, default=Path("checkpoints/ar_subgoal/v11_fwd_dense/ar_subgoal.pt"))
    ap.add_argument("--iql-ckpt", type=Path, default=Path("checkpoints/iql/pick_v2_rel/iql.pt"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])

    reg, task_list, R = _load_reg(args.reg_ckpt, device)
    tid = task_list.index("NeedlePick")
    mod, cls = TASK_REGISTRY["NeedlePick"]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    np.random.seed(args.seed); obs = env.reset()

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

    prev = np.zeros(5, dtype=np.float32)
    plan = []
    for k in range(10):
        q = query(k, prev); plan.append(q)
        prev = np.array([q["dxyz"][0], q["dxyz"][1], q["dxyz"][2], q["yaw"], q["jaw_sign"]])
        if q["done_p"] > 0.5: break

    print(f"Plan emitted: {len(plan)} subgoals")
    for i, sub in enumerate(plan):
        print(f"  subgoal {i}: dxyz={sub['dxyz'].round(4)} yaw={sub['yaw']:+.3f} jaw={sub['jaw_sign']:+.1f}")

    # Run execution, log each step
    total = 0
    print(f"\n{'step':>4} {'subgoal':>7} {'jaw':>4} {'EE_xyz':>28} {'needle_xyz':>28} {'d_ee_needle':>11} {'n_yaw':>7}")
    ach0 = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
    for idx, sub in enumerate(plan):
        ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
        des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
        is_last = idx == len(plan) - 1
        jaw_sign = sub["jaw_sign"]
        feedback = "achieved" if sub["jaw_sign"] < 0 and not is_last else ("achieved" if is_last else "ee")
        # Use model's own feedback actually (for forward)
        # Just use q["feedback_p"] ... we didn't store it here. Default to: ee for non-last, achieved for last
        feedback = "achieved" if is_last else "ee"
        target_xyz = (ach_now + sub["dxyz"]).astype(np.float32) if not is_last else des_now.astype(np.float32)
        target_roll = sub["yaw"]
        for _ in range(80):
            if total >= 250: break
            v = _pad(obs["observation"], S)
            ee_now = v[:3]
            g_vec = (target_xyz - ee_now).astype(np.float32)
            s = torch.from_numpy(v).unsqueeze(0).to(device)
            g = torch.from_numpy(np.concatenate([g_vec, [jaw_sign]]).astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                a = pi.act(s, g).squeeze(0).cpu().numpy()
            a[:3] = np.clip(15.0 * g_vec, -1.0, 1.0)
            cr = float(v[5])
            dr = (target_roll - cr + np.pi/2) % np.pi - np.pi/2
            a[3] = 0.0 if abs(dr) < 0.05 else float(np.clip(3.0 * dr, -0.3, 0.3))
            a[4] = jaw_sign
            a = np.clip(a, -1.0, 1.0)
            obs, _, env_done, info = env.step(a)
            total += 1
            ee = v[:3]; needle = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            needle_yaw = _pad(obs["observation"], S)[18]
            d = float(np.linalg.norm(ee - needle))
            # Log every 5 steps or on subgoal transition or when jaw is closed
            if total % 5 == 0 or (jaw_sign < 0 and total % 2 == 0):
                print(f"{total:>4} {idx:>7} {jaw_sign:+.1f} "
                       f"({ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}) "
                       f"({needle[0]:+.3f},{needle[1]:+.3f},{needle[2]:+.3f}) "
                       f"{d*1000:>9.1f}mm {needle_yaw:+.3f}")
            d_target = float(np.linalg.norm(ee - target_xyz))
            if d_target < 0.003:
                print(f"  arrived at subgoal {idx}")
                for _ in range(30 if jaw_sign < 0 else 10):
                    if total >= 250: break
                    ha = a.copy(); ha[3] = 0.0; ha[4] = jaw_sign
                    obs, _, _, info = env.step(ha); total += 1
                    ee = _pad(obs["observation"], S)[:3]
                    needle = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                    d = float(np.linalg.norm(ee - needle))
                    if total % 3 == 0:
                        print(f"{total:>4} {idx:>7} HOLD jaw={jaw_sign:+.1f} "
                               f"EE=({ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}) "
                               f"needle=({needle[0]:+.3f},{needle[1]:+.3f},{needle[2]:+.3f}) "
                               f"d={d*1000:.1f}mm")
                break
        if total >= 250: break
    print(f"\nFinal: needle={obs['achieved_goal']}  desired_goal={obs['desired_goal']}")


if __name__ == "__main__":
    main()

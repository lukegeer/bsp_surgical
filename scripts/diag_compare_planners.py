"""Diagnostic: print emitted subgoals from fwd and bwd models for the same obs.

Compare target_xyz predictions to see why backward's approach target is ~5cm off.
"""
from __future__ import annotations
import argparse, importlib
from pathlib import Path
import numpy as np, torch

from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


TASK_REGISTRY = {
    "NeedlePick":     ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve":  ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--fwd-ckpt", type=Path, required=True)
    ap.add_argument("--bwd-ckpt", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fwd, fwd_tasks, FR = _load(args.fwd_ckpt, device)
    bwd, bwd_tasks, BR = _load(args.bwd_ckpt, device)
    tid = fwd_tasks.index(args.task)

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    np.random.seed(args.seed); obs = env.reset()

    ach = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
    des = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
    ee = np.asarray(obs["observation"], dtype=np.float32)[:3]
    print(f"\n=== {args.task} seed {args.seed} ===")
    print(f"  EE start       : {ee}")
    print(f"  achieved_goal  : {ach}")
    print(f"  desired_goal   : {des}")

    def _query(reg, R, step_k, prev):
        prop = torch.from_numpy(_pad(obs["observation"], R)).unsqueeze(0).to(device)
        ach_t = torch.from_numpy(ach).unsqueeze(0).to(device)
        des_t = torch.from_numpy(des).unsqueeze(0).to(device)
        sk = torch.tensor([step_k], device=device, dtype=torch.long)
        ps = torch.from_numpy(prev.astype(np.float32)).unsqueeze(0).to(device)
        t = torch.tensor([tid], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(prop, ach_t, des_t, sk, ps, t).squeeze(0).cpu().numpy()
        return out

    def _print_emission(prefix, reg, R, label, idx_names):
        print(f"\n{prefix} emissions (start obs, autoregressive chain):")
        prev = np.zeros(5, dtype=np.float32)
        for k in range(6):
            o = _query(reg, R, k, prev)
            dxyz = o[:3]; yaw = o[3]; jaw_l = o[4]
            done_p = 1/(1+np.exp(-o[5]))
            feedback_p = 1/(1+np.exp(-o[6]))
            target = ach + dxyz
            fb = "achieved" if feedback_p > 0.5 else "ee"
            print(f"  {label}={k}  dxyz={dxyz.round(4)}  target={target.round(4)}  "
                   f"jaw={'+' if jaw_l>0 else '-'}  done_p={done_p:.3f}  fb={fb}({feedback_p:.2f})")
            prev = np.array([dxyz[0], dxyz[1], dxyz[2], yaw, +0.5 if jaw_l>0 else -0.5])
            if done_p > 0.5: break

    _print_emission("FORWARD", fwd, FR, "k", None)
    _print_emission("BACKWARD", bwd, BR, "b", None)


if __name__ == "__main__":
    main()

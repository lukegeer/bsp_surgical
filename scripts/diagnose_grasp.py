"""Diagnose why pick grasp fails.

Runs N NeedlePick episodes with the current monolithic IQL + rule planner,
and at the exact step the grasp jaw-close command first fires, records:
  - ee xyz           (obs[:3])
  - ee roll          (obs[5])   — gripper orientation about its long axis
  - needle tip xyz   (obs["achieved_goal"])
  - needle yaw       (obs[18])  — target yaw the oracle would rotate to
  - relative offset  (ee - needle)

Labels each episode:
  - task_success:   env.info["is_success"] ever fires
  - grasp_success:  needle moves more than 2 cm between grasp-close-frame
                    and end of episode (if it didn't move, grasp failed)

Prints the two cohorts (grasp_success vs not) and compares stats. Also
prints the oracle's distribution at the same moment for calibration.
"""
from __future__ import annotations
import argparse
import importlib
from pathlib import Path

import numpy as np
import torch

from bsp_surgical.data.io import load_trajectory
from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.inference.primitive_library import REGISTRY as PRIMS


TASK_REGISTRY = {
    "NeedlePick": ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
}


def load_policies(ckpt_dir: Path | None, ckpt: Path | None, device):
    if ckpt_dir:
        policies = {}
        for p in sorted(Path(ckpt_dir).glob("iql_*.pt")):
            ck = torch.load(p, map_location=device, weights_only=False)
            S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
            pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
            pi.load_state_dict(ck["pi"])
            policies[p.stem.replace("iql_", "", 1)] = pi
        policies[None] = next(iter(policies.values()))
        return policies
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(ck["pi"])
    return {None: pi}


def oracle_grasp_stats(data_dirs, n: int = 200) -> dict:
    """Aggregate (ee - needle) at the oracle's jaw-close frame."""
    diffs, rolls, yaws = [], [], []
    for d in data_dirs:
        for ep in sorted(Path(d).glob("ep_*.npz"))[:n]:
            t = load_trajectory(ep)
            jaws = t.actions[:, -1]
            if not (jaws < 0).any(): continue
            k = int(np.argmax(jaws < 0))
            if k < 1: continue
            diffs.append(t.proprioception[k, :3] - t.proprioception[k, 13:16])
            rolls.append(t.proprioception[k, 5])
            yaws.append(t.proprioception[0, 18])
    return dict(diff=np.asarray(diffs), roll=np.asarray(rolls), yaw=np.asarray(yaws))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iql-ckpt", type=Path,
                    default=Path("checkpoints/iql/pick_v2_rel/iql.pt"))
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--oracle-data-dirs", type=Path, nargs="+",
                    default=[Path("data/needle_pick_var"),
                             Path("data/needle_pick_var2")])
    args = ap.parse_args()

    device = torch.device(args.device)
    policies = load_policies(None, args.iql_ckpt, device)
    pi = policies[None]
    mod, cls = TASK_REGISTRY["NeedlePick"]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    rows = []
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        plan = ["approach_needle", "grasp_needle", "lift_to_goal"]
        total = 0; success = False
        grasp_frame_data = None
        initial_needle = np.asarray(obs["achieved_goal"], dtype=np.float32).copy()

        for prim_name in plan:
            wp = PRIMS[prim_name](obs, {})
            jaw_target = wp.target_jaw
            feedback = wp.feedback
            min_hold = wp.min_hold_steps
            target_xyz = wp.target_xyz
            steps_this = 0
            while steps_this < 50 and total < args.max_steps:
                v = np.asarray(obs["observation"], dtype=np.float32)
                ee = v[:3] if feedback == "ee" else np.asarray(
                    obs["achieved_goal"], dtype=np.float32)
                s = torch.from_numpy(v).unsqueeze(0).to(device)
                g_vec = (target_xyz - ee).astype(np.float32)
                g = torch.from_numpy(np.concatenate([g_vec, [jaw_target]])
                                     .astype(np.float32)).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g).squeeze(0).cpu().numpy()
                rel_t = (target_xyz - ee).astype(np.float32)
                a[:3] = np.clip(args.pd_gain * rel_t, -1.0, 1.0)
                a[4] = jaw_target if abs(jaw_target) > 0.1 else 0.0

                # Capture the FIRST frame where the commanded jaw goes <0.
                if a[4] < 0 and grasp_frame_data is None:
                    grasp_frame_data = {
                        "ee_xyz": v[:3].copy(),
                        "ee_roll": float(v[5]),
                        "needle_xyz": np.asarray(obs["achieved_goal"], dtype=np.float32).copy(),
                        "needle_yaw": float(v[18]),
                        "ee_minus_needle": (v[:3] - np.asarray(obs["achieved_goal"])).copy(),
                        "step": total,
                    }
                obs, _, done, info = env.step(np.clip(a, -1, 1))
                total += 1; steps_this += 1
                d_to_target = float(np.linalg.norm(
                    (v[:3] if feedback == "ee" else np.asarray(obs["achieved_goal"]))
                    - target_xyz))
                if d_to_target < 0.003:
                    for _ in range(min_hold):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(np.clip(a, -1, 1))
                        total += 1
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if done or total >= args.max_steps: break
            if success or total >= args.max_steps: break

        final_needle = np.asarray(obs["achieved_goal"], dtype=np.float32).copy()
        needle_moved = float(np.linalg.norm(final_needle - initial_needle))
        grasp_ok = needle_moved > 0.02   # 2 cm threshold
        rows.append({
            "ep": i, "task_ok": success, "grasp_ok": grasp_ok,
            "needle_moved_m": needle_moved,
            **(grasp_frame_data or {}),
        })

    # ----- analyse -----
    succ = [r for r in rows if r["grasp_ok"]]
    fail = [r for r in rows if not r["grasp_ok"]]
    print(f"\nepisodes: {len(rows)}   grasp_success: {len(succ)}   grasp_fail: {len(fail)}")
    print(f"                         task_success : "
          f"{sum(r['task_ok'] for r in rows)}")

    def stat(label, key):
        if not rows or key not in rows[0]:
            print(f"  {label}: (no data)"); return
        # arrays per cohort
        ok = np.array([r[key] for r in succ if key in r])
        ng = np.array([r[key] for r in fail if key in r])
        fmt = lambda a: (np.round(a.mean(axis=0), 4),
                         np.round(a.std(axis=0),  4),
                         np.round(np.abs(a).mean(axis=0), 4))
        if ok.size:
            m, s, am = fmt(ok); print(f"  [ok]  {label:20s} mean={m}  std={s}  |mean|={am}")
        if ng.size:
            m, s, am = fmt(ng); print(f"  [ng]  {label:20s} mean={m}  std={s}  |mean|={am}")

    print("\n--- at the commanded-grasp frame ---")
    for k in ("ee_xyz", "needle_xyz", "ee_minus_needle", "ee_roll", "needle_yaw"):
        stat(k, k)

    # Oracle reference
    print("\n--- oracle baseline (same measurement, 400 demos) ---")
    o = oracle_grasp_stats(args.oracle_data_dirs, n=200)
    print(f"  ee - needle   mean={o['diff'].mean(0).round(4)}  std={o['diff'].std(0).round(4)}")
    print(f"  ee roll       mean={o['roll'].mean():.4f}         std={o['roll'].std():.4f}")
    print(f"  needle yaw    mean={o['yaw'].mean():.4f}          std={o['yaw'].std():.4f}")


if __name__ == "__main__":
    main()

"""Eval IQL actuator driven by a LEARNED subgoal regressor.

Replaces the hand-coded primitive_library formulas with a neural net
that maps (proprio_start, phase_id) → (target_xyz, target_roll).
The rest of the pipeline (jaw / feedback / min_hold_steps) comes from
a fixed per-phase contract — these are primitive-type constants, not
subgoals.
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
from bsp_surgical.models.subgoal_regressor import SubgoalRegressor, PHASE_TO_ID
from bsp_surgical.inference.primitive_library import Waypoint


TASK_REGISTRY = {
    "NeedleReach":   ("surrol.tasks.needle_reach_RL", "NeedleReach"),
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
    "PegTransfer":   ("surrol.tasks.peg_transfer_RL", "PegTransferRL"),
}

# Primitive-type contract (jaw / feedback / min_hold / pos_tol / roll_tol).
_PHASE_CONTRACT = {
    "approach_needle":  dict(jaw=+0.5, feedback="ee",       hold=0,  pos=0.002,  roll=0.005, use_roll=True),
    "descend_to_grasp": dict(jaw=+0.5, feedback="ee",       hold=2,  pos=0.001,  roll=0.010, use_roll=True),
    "grasp_needle":     dict(jaw=-0.5, feedback="ee",       hold=15, pos=0.0008, roll=0.015, use_roll=True),
    "lift_to_goal":     dict(jaw=-0.5, feedback="achieved", hold=3,  pos=0.003,  roll=0.050, use_roll=False),
}

DEFAULT_PLANS = {
    "NeedleReach":   ["lift_to_goal"],
    "NeedlePick":    ["approach_needle", "descend_to_grasp",
                      "grasp_needle", "lift_to_goal"],
    "GauzeRetrieve": ["approach_needle", "descend_to_grasp",
                      "grasp_needle", "lift_to_goal"],
    "PegTransfer":   ["approach_needle", "descend_to_grasp",
                      "grasp_needle", "lift_to_goal"],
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
    ap.add_argument("--reg-ckpt", type=Path, required=True,
                    help="Path to subgoal regressor checkpoint.")
    ap.add_argument("--out-dir",  type=Path, required=True)
    ap.add_argument("--num-episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-steps-per-wp", type=int, default=80)
    ap.add_argument("--pd-gain", type=float, default=15.0)
    ap.add_argument("--pd-gain-roll", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mask-proprio", action="store_true",
                    help="Zero proprio input for non-lift phases (matches v11+ training).")
    ap.add_argument("--regen-on-fail", type=int, default=0,
                    help="If a waypoint fails to arrive within max-steps-per-wp, "
                         "re-query the regressor with current (unmasked) proprio "
                         "and retry up to N additional times. 0 = disabled.")
    ap.add_argument("--override-dz", type=float, nargs=3, metavar=("APPROACH", "DESCEND", "GRASP"),
                    default=None,
                    help="Override the regressor's z-offset for the 3 grasp phases. "
                         "Ablation: tests whether the actuator/planner pipeline works "
                         "correctly when given the right per-object z-offset.")
    ap.add_argument("--use-oracle-wp", action="store_true",
                    help="Use env._waypoints as absolute targets instead of the "
                         "regressor. Isolates actuator from planner for ablation.")
    ap.add_argument("--anchor-xy", action="store_true",
                    help="Anchor xy to current achieved_goal; keep only regressor dz. "
                         "Reduces 5-6mm per-episode xy noise in the learned residual.")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = _device(args.device)

    ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=H).to(device).eval()
    pi.load_state_dict(ck["pi"])

    reg_ck = torch.load(args.reg_ckpt, map_location=device, weights_only=False)
    # v11+ was trained with dropout=0 to allow the net to collapse exactly
    # to a learned constant for masked-proprio phases. Load with the same
    # arch or the state_dict keys shift.
    reg = SubgoalRegressor(proprio_dim=reg_ck["obs_dim"],
                            num_phases=len(reg_ck["phase_to_id"]),
                            hidden=reg_ck["hidden"],
                            output_dim=reg_ck["output_dim"],
                            dropout=0.0).to(device).eval()
    reg.load_state_dict(reg_ck["model"])
    print(f"loaded IQL (obs={S}) + regressor (obs={reg_ck['obs_dim']})")

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    def _make_waypoint(name, obs, masked):
        """Query regressor for one phase and build a Waypoint from current obs.
        `masked=True` reproduces training-time input (zero proprio for grasp
        phases). `masked=False` passes the real current proprio — used on
        regeneration attempts when the first try failed."""
        phase_id = PHASE_TO_ID[name]
        prop = _pad(obs["observation"], reg_ck["obs_dim"])
        use_zero = (name != "lift_to_goal" and masked)
        p_in = torch.zeros(reg_ck["obs_dim"]) if use_zero else torch.from_numpy(prop)
        p  = p_in.unsqueeze(0).to(device)
        ph = torch.tensor([phase_id], device=device, dtype=torch.long)
        with torch.no_grad():
            out = reg(p, ph).squeeze(0).cpu().numpy()
        c = _PHASE_CONTRACT[name]
        anchor = np.asarray(obs["achieved_goal"], dtype=np.float32)
        desired = np.asarray(obs["desired_goal"], dtype=np.float32)
        if args.override_dz is not None and name in ("approach_needle", "descend_to_grasp", "grasp_needle"):
            idx = {"approach_needle": 0, "descend_to_grasp": 1, "grasp_needle": 2}[name]
            out = np.array([0.0, 0.0, float(args.override_dz[idx]), out[3]], dtype=np.float32)
        if name == "lift_to_goal":
            target_xyz = desired
        elif args.anchor_xy:
            target_xyz = np.array([anchor[0], anchor[1], anchor[2] + float(out[2])],
                                   dtype=np.float32)
        else:
            target_xyz = (anchor + out[:3]).astype(np.float32)
        target_roll = None
        if c["use_roll"] and args.task != "GauzeRetrieve":
            target_roll = float(np.asarray(obs["observation"])[18] % np.pi)
        return Waypoint(target_xyz=target_xyz, target_jaw=c["jaw"],
                         feedback=c["feedback"], min_hold_steps=c["hold"],
                         target_roll=target_roll, pos_tol=c["pos"], roll_tol=c["roll"])

    plan_names = DEFAULT_PLANS[args.task]
    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        if args.use_oracle_wp:
            # Call oracle once to populate env._waypoints, then hand the
            # first 4 waypoints to the actuator. Tests actuator in isolation.
            env.get_oracle_action(obs)
            oracle_wps = env._waypoints
            # Map oracle wps to our 4-phase contract:
            #   wp0 (above obj, open) → approach
            #   wp1 (approach, open)  → descend
            #   wp2 (grasp, close)    → grasp
            #   wp3 (lift, close)     → lift  (replace target with desired_goal if present)
            waypoints = []
            for idx, name in enumerate(plan_names):
                c = _PHASE_CONTRACT[name]
                if idx >= len(oracle_wps) or oracle_wps[idx] is None:
                    break
                owp = oracle_wps[idx]
                target_xyz = np.asarray(owp[:3], dtype=np.float32)
                if name == "lift_to_goal":
                    target_xyz = np.asarray(obs["desired_goal"], dtype=np.float32)
                target_roll = float(owp[3]) if c["use_roll"] and args.task != "GauzeRetrieve" else None
                waypoints.append(Waypoint(
                    target_xyz=target_xyz, target_jaw=c["jaw"],
                    feedback=c["feedback"], min_hold_steps=c["hold"],
                    target_roll=target_roll,
                    pos_tol=c["pos"], roll_tol=c["roll"]))
        else:
            # Generate ALL subgoals from the episode's START proprio.
            waypoints = [_make_waypoint(n, obs, masked=args.mask_proprio)
                          for n in plan_names if n in PHASE_TO_ID]

        total = 0; success = False; wp_log = []
        for wp_idx, wp in enumerate(waypoints):
            name = plan_names[wp_idx]
            attempts_left = args.regen_on_fail
            regens = 0
            arrived = False
            min_dist = float("inf")
            steps_this = 0
            target_xyz = wp.target_xyz; target_jaw = wp.target_jaw
            # Outer loop: retry this waypoint up to `regen_on_fail` times.
            # On each retry we re-query the regressor with current (unmasked)
            # proprio — this turns an open-loop planner into a closed-loop
            # one. For v13 (masked-training) the unmasked regenerate may
            # produce garbage on purely constant phases; caller decides
            # whether to enable by passing --regen-on-fail.
            while True:
                done_wp = False
                while steps_this < args.max_steps_per_wp and total < args.max_steps:
                    v = _pad(obs["observation"], S)
                    ee_now = (np.asarray(obs["achieved_goal"], dtype=np.float32)
                               if wp.feedback == "achieved" else v[:3])
                    g_vec = (target_xyz - ee_now).astype(np.float32)
                    s = torch.from_numpy(v).unsqueeze(0).to(device)
                    g = torch.from_numpy(np.concatenate([g_vec, [target_jaw]])
                                         .astype(np.float32)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        a = pi.act(s, g).squeeze(0).cpu().numpy()
                    a[:3] = np.clip(args.pd_gain * g_vec, -1.0, 1.0)
                    if wp.target_roll is not None:
                        cr = float(v[5]); dr = (wp.target_roll - cr + np.pi/2) % np.pi - np.pi/2
                        if abs(dr) < (wp.roll_tol or 0.05):
                            a[3] = 0.0
                        else:
                            a[3] = float(np.clip(args.pd_gain_roll * dr, -0.3, 0.3))
                    else:
                        dr = 0.0; a[3] = 0.0
                    a[4] = target_jaw if abs(target_jaw) > 0.1 else 0.0
                    a = np.clip(a, -1.0, 1.0)
                    obs, _, done, info = env.step(a)
                    total += 1; steps_this += 1
                    ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)
                                if wp.feedback == "achieved" else _pad(obs["observation"], S)[:3])
                    d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                    min_dist = min(min_dist, d_xyz)
                    roll_ok = wp.target_roll is None or abs(dr) < (wp.roll_tol or 0.05)
                    if d_xyz < (wp.pos_tol or 0.003) and roll_ok:
                        arrived = True; done_wp = True
                        hold_a = a.copy(); hold_a[3] = 0.0
                        if abs(target_jaw) > 0.1: hold_a[4] = target_jaw
                        for _ in range(wp.min_hold_steps):
                            if total >= args.max_steps: break
                            obs, _, _, info = env.step(hold_a)
                            total += 1
                            if info.get("is_success"): success = True; break
                        break
                    if info.get("is_success"): success = True; done_wp = True; break
                    if done or total >= args.max_steps: done_wp = True; break
                if arrived or success or total >= args.max_steps or attempts_left <= 0:
                    break
                # Regenerate the waypoint from *current* obs (unmasked so the
                # net sees real state). Reset steps_this so the retry has a
                # fresh budget, but keep `total` so the per-episode cap still
                # binds.
                wp = _make_waypoint(name, obs, masked=False)
                target_xyz = wp.target_xyz; target_jaw = wp.target_jaw
                steps_this = 0
                attempts_left -= 1
                regens += 1
            wp_log.append({"wp": wp_idx, "name": plan_names[wp_idx],
                            "min_dist": round(min_dist, 4), "arrived": arrived,
                            "steps": steps_this, "regens": regens})
            if success or total >= args.max_steps: break
        successes.append(success); step_counts.append(total)
        per_ep.append({"ep": i, "success": success, "steps": total, "wps": wp_log})
        print(f"  ep {i:2d} success={int(success)} steps={total}", flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== LEARNED-SUBGOAL eval ({args.task}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}   wallclock: {dt:.1f}s")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump({"task": args.task, "plan": plan_names,
                   "success_rate": rate, "mean_steps": float(np.mean(step_counts)),
                   "per_episode": per_ep}, f, indent=2)


if __name__ == "__main__":
    main()

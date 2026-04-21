"""Eval IQL policy on NeedlePick / NeedleReach with oracle-picked waypoints.

The planner (oracle here, LLM later) gives us an ordered list of goals
(target_xyz, target_jaw) per phase. The IQL policy drives between them.

For NeedlePick:
  wp0 = (needle_xyz, jaw_open)     # approach
  wp1 = (needle_xyz, jaw_close)    # grasp  (same pos, different jaw)
  wp2 = (desired_goal_xyz, jaw_close)  # lift

For NeedleReach:
  wp0 = (desired_goal_xyz, jaw_open)

Advances to the next waypoint when ee is within --gate-eps of the
target_xyz AND the last action's jaw matches target_jaw (or after a
per-waypoint step budget expires).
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
from bsp_surgical.inference.primitive_library import (
    REGISTRY as PRIMITIVES, Waypoint,
)
from bsp_surgical.inference.llm_planner import make_planner


TASK_REGISTRY = {
    "NeedleReach":   ("surrol.tasks.needle_reach_RL", "NeedleReach"),
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2", "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL", "GauzeRetrieve"),
}


def _device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _proprio(obs, obs_dim: int) -> np.ndarray:
    p = np.asarray(obs["observation"], dtype=np.float32)
    if p.shape[0] < obs_dim:
        p = np.concatenate([p, np.zeros(obs_dim - p.shape[0], dtype=np.float32)])
    elif p.shape[0] > obs_dim:
        p = p[:obs_dim]
    return p


DEFAULT_PLANS: dict[str, list[str]] = {
    "NeedleReach":   ["reach_goal"],
    "NeedlePick":    ["approach_needle", "descend_to_grasp",
                      "grasp_needle", "lift_to_goal"],
    # Zero-shot: reuse the pick-and-lift primitives (same obs layout +
    # same 4.74 cm gripper offset). The library is intentionally task-
    # agnostic — "approach_needle" here means "approach the object the
    # env exposes as achieved_goal," regardless of its identity.
    "GauzeRetrieve": ["approach_object", "descend_to_object",
                      "grasp_object", "lift_object"],
}


def _expand_plan(plan: list[str], obs, ctx: dict) -> list[Waypoint]:
    return [PRIMITIVES[name](obs, ctx) for name in plan]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASK_REGISTRY), required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--iql-ckpt", type=Path, default=None,
                    help="Single IQL checkpoint (monolithic actuator).")
    ap.add_argument("--iql-ckpt-dir", type=Path, default=None,
                    help="Directory containing iql_<primitive>.pt per phase. "
                         "If set, we load one policy per primitive and switch "
                         "policies as the plan advances through phases.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gate-eps", type=float, default=0.012,
                    help="Advance to next waypoint when ee within this many metres "
                         "of target_xyz AND jaw matches.")
    ap.add_argument("--max-steps-per-wp", type=int, default=None,
                    help="Per-waypoint step budget (default max_steps // n_wp).")
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--relative-goal", action="store_true", default=True,
                    help="Pass goal as (target_xyz - ee_xyz_now, target_jaw).")
    ap.add_argument("--absolute-goal", dest="relative_goal", action="store_false",
                    help="Pass absolute target (legacy).")
    ap.add_argument("--p-damp", type=float, default=0.05,
                    help="Scale xyz action by min(1, ||rel|| / p_damp) to prevent "
                         "overshoot near goal. Set 0 to disable.")
    ap.add_argument("--pd-xyz", action="store_true",
                    help="Use a proportional controller for xyz (a_xyz = "
                         "clip(pd_gain * rel, -1, 1)) and keep the learned jaw "
                         "head only. Hybrid actuator used by the primitive "
                         "planner: RL learns jaw timing, control handles position.")
    ap.add_argument("--pd-gain", type=float, default=10.0,
                    help="Gain for the xyz P-controller (action per metre of error).")
    ap.add_argument("--pd-gain-roll", type=float, default=2.0,
                    help="Gain for the roll P-controller (action per radian of error). "
                         "Much lower than xyz because env translates action[3] ~0.5 rad "
                         "per unit action (vs ~2 cm per unit xyz action).")
    ap.add_argument("--roll-gate-eps", type=float, default=0.05,
                    help="Advance to next waypoint only when |roll_error| < this (rad).")
    ap.add_argument("--planner-jaw", action="store_true", default=True,
                    help="Take the jaw command from the plan (primitive library) "
                         "instead of the learned classifier. Standard hierarchical "
                         "split: planner owns discrete skills, controller owns "
                         "continuous xyz.")
    ap.add_argument("--learned-jaw", dest="planner_jaw", action="store_false",
                    help="Use the IQL jaw classifier's output.")
    ap.add_argument("--plan", nargs="+", default=None,
                    help="Hardcoded ordered list of primitive names. If omitted, "
                         "uses the planner (--planner) to generate one per episode.")
    ap.add_argument("--planner", choices=["rule", "llm"], default="rule",
                    help="Which planner to use when --plan is not given. "
                         "`rule` is a hardcoded table; `llm` calls Claude via "
                         "Anthropic API (falls back to `rule` if unavailable).")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = _device(args.device)
    assert args.iql_ckpt or args.iql_ckpt_dir, \
        "must pass --iql-ckpt or --iql-ckpt-dir"
    policies: dict[str | None, SplitActionPolicy] = {}
    if args.iql_ckpt is not None:
        ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
        S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
        pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=H).to(device).eval()
        pi.load_state_dict(ck["pi"])
        policies[None] = pi    # fallback for primitives without a dedicated ckpt
        print(f"loaded monolithic IQL: obs={S} goal={G} action={A} hidden={H}")
    if args.iql_ckpt_dir is not None:
        for ckpt_path in sorted(Path(args.iql_ckpt_dir).glob("iql_*.pt")):
            name = ckpt_path.stem.replace("iql_", "", 1)
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            S, G, A, H = ck["obs_dim"], ck["goal_dim"], ck["action_dim"], ck["hidden"]
            pi = SplitActionPolicy(S, G, cont_dim=A - 1,
                                    hidden=H).to(device).eval()
            pi.load_state_dict(ck["pi"])
            policies[name] = pi
            print(f"loaded per-phase IQL [{name}]: hidden={H}")
        if not policies:
            raise RuntimeError(f"no iql_*.pt under {args.iql_ckpt_dir}")
        # If the caller didn't also pass --iql-ckpt, use the first loaded
        # policy as the fallback (for unknown primitive names).
        if None not in policies:
            policies[None] = next(iter(policies.values()))
    S = next(iter(policies.values())).trunk[0].in_features - 4  # state_dim + 4 = in
    G = 4

    mod, cls = TASK_REGISTRY[args.task]
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)

    successes, step_counts, per_ep = [], [], []
    t0 = time.time()
    planner = make_planner(args.planner) if args.plan is None else None
    for i in range(args.num_episodes):
        np.random.seed(args.seed + i); obs = env.reset()
        if args.plan is not None:
            plan_names = args.plan
        else:
            plan_names = planner.plan(args.task, obs)
        if i == 0:
            print(f"plan[0]: {plan_names}")
        waypoints = _expand_plan(plan_names, obs, {"task": args.task})
        n_wp = len(waypoints)
        budget = args.max_steps_per_wp or max(1, args.max_steps // n_wp)

        total = 0; success = False
        wp_log = []
        for wp_idx, wp in enumerate(waypoints):
            target_xyz = wp.target_xyz
            target_jaw = wp.target_jaw
            feedback = wp.feedback
            min_hold = wp.min_hold_steps
            prim_name = plan_names[wp_idx]
            pi = policies.get(prim_name, policies[None])
            steps_this = 0; min_dist = float("inf"); arrived = False
            while steps_this < budget and total < args.max_steps:
                s_np = _proprio(obs, S)
                s = torch.from_numpy(s_np).unsqueeze(0).to(device)
                # Choose the body we're tracking toward the target.
                if feedback == "achieved":
                    ee_now = np.asarray(obs["achieved_goal"], dtype=np.float32)
                else:
                    ee_now = s_np[:3].astype(np.float32)
                g_vec = (target_xyz - ee_now).astype(np.float32) if args.relative_goal \
                        else target_xyz.astype(np.float32)
                g = torch.from_numpy(
                    np.concatenate([g_vec, [target_jaw]]).astype(np.float32)
                ).unsqueeze(0).to(device)
                with torch.no_grad():
                    a = pi.act(s, g, deterministic=args.deterministic)
                a_np = a.squeeze(0).cpu().numpy()

                if args.pd_xyz:
                    # Hybrid actuator: P-control for xyz. For grasp-phase
                    # primitives the library also emits a target_roll
                    # (closed-form: needle_yaw mod π). P-control the roll
                    # too; otherwise keep the IQL policy's learned d_yaw.
                    rel_target = (target_xyz - ee_now).astype(np.float32)
                    a_np[:3] = np.clip(args.pd_gain * rel_target, -1.0, 1.0)
                    # If this primitive demands z-descent with jaws open near
                    # the object, slow it down so open jaws can't push the
                    # object sideways. Approach has jaw=+0.5 and usually a
                    # large vertical error when entering — slow descent
                    # gives the IQL + PD more time to stay straight.
                    if abs(target_jaw) > 0.1 and target_jaw > 0 and rel_target[2] < -0.003:
                        a_np[2] = max(a_np[2], -0.25)  # cap downward-z speed
                    if wp.target_roll is not None:
                        current_roll = float(s_np[5])
                        d_roll = wp.target_roll - current_roll
                        # Wrap to the short-way-around: jaws are symmetric,
                        # so rotating by π achieves the same grasp. If the
                        # error is > π/2, go the other way (equivalent
                        # orientation, shorter path).
                        d_roll = (d_roll + np.pi / 2) % np.pi - np.pi / 2
                        # Deadband: once within roll_tol, don't command any
                        # roll — stops jaws oscillating laterally during
                        # descent and knocking the needle.
                        if abs(d_roll) < wp.roll_tol:
                            a_np[3] = 0.0
                        else:
                            a_np[3] = float(np.clip(args.pd_gain_roll * d_roll, -0.3, 0.3))
                elif args.p_damp > 0:
                    # Pure learned policy: proportional damping near goal.
                    dist_to_target = float(np.linalg.norm(target_xyz - ee_now))
                    damp = min(1.0, dist_to_target / args.p_damp)
                    a_np[:4] = a_np[:4] * damp

                # Jaw command: the planner owns this (primitive library encodes
                # the required jaw state). With IQL's advantage weighting we saw
                # the jaw classifier collapse to always-open due to class
                # imbalance, so we take the jaw verbatim from the plan.
                if abs(target_jaw) < 0.1:
                    a_np[-1] = 0.0
                elif args.planner_jaw:
                    a_np[-1] = float(target_jaw)
                else:
                    a_np[-1] = -0.5 if a_np[-1] < 0 else 0.5
                # Clip to SurRoL's action range.
                a_np[:4] = np.clip(a_np[:4], -1.0, 1.0)
                obs, _, done, info = env.step(a_np)
                total += 1; steps_this += 1
                if feedback == "achieved":
                    ee_xyz = np.asarray(obs["achieved_goal"], dtype=np.float32)
                else:
                    ee_xyz = np.asarray(obs["observation"], dtype=np.float32)[:3]
                d = float(np.linalg.norm(ee_xyz - target_xyz))
                min_dist = min(min_dist, d)
                # jaw-match requirement only matters when target_jaw != 0
                # (i.e., for pick's grasp/lift waypoints)
                jaw_match = (abs(target_jaw) < 0.1
                             or np.sign(a_np[-1]) == np.sign(target_jaw))
                pos_tol  = wp.pos_tol  if wp.pos_tol  is not None else args.gate_eps
                roll_tol = wp.roll_tol if wp.roll_tol is not None else args.roll_gate_eps
                if wp.target_roll is not None:
                    d_roll_wrapped = (wp.target_roll - float(s_np[5]) + np.pi / 2) \
                                      % np.pi - np.pi / 2
                    roll_ok = abs(d_roll_wrapped) < roll_tol
                else:
                    roll_ok = True
                if d < pos_tol and jaw_match and roll_ok:
                    arrived = True
                    # Hold command: reuse the last action so the small PD
                    # residual keeps us on target, but force jaw to the
                    # primitive's target_jaw and zero d_yaw so roll can't
                    # drift during the hold.
                    hold_action = a_np.copy()
                    hold_action[3] = 0.0
                    if abs(target_jaw) > 0.1:
                        hold_action[4] = target_jaw
                    for _ in range(min_hold):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(hold_action)
                        total += 1
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if done or total >= args.max_steps: break
            wp_log.append({"wp": wp_idx, "min_dist": round(min_dist, 4),
                           "arrived": arrived, "steps": steps_this})
            if success or total >= args.max_steps: break
        successes.append(success); step_counts.append(total)
        per_ep.append({"ep": i, "success": success, "steps": total, "wps": wp_log})
        print(f"  ep {i:2d} success={int(success)} steps={total} wps={wp_log}",
              flush=True)

    rate = float(np.mean(successes))
    dt = time.time() - t0
    print(f"\n=== IQL + ORACLE-PLAN ({args.task}) ===")
    print(f"  success: {sum(successes)}/{args.num_episodes} = {rate:.1%}")
    print(f"  mean steps: {float(np.mean(step_counts)):.1f}")
    print(f"  wallclock: {dt:.1f}s")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump({
            "task": args.task, "success_rate": rate,
            "mean_steps": float(np.mean(step_counts)),
            "per_episode": per_ep,
        }, f, indent=2)
    print(f"wrote {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()

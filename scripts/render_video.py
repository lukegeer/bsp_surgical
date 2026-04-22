"""Render an MP4 video of a single eval episode using SurRoL's built-in
rgb_array render mode (EGL headless, no display needed).
"""
from __future__ import annotations
import argparse, importlib, time
from pathlib import Path
import numpy as np, torch, imageio

from bsp_surgical.models.iql import SplitActionPolicy
from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


TASK_REGISTRY = {
    "NeedlePick":    ("surrol.tasks.needle_pick_RL_2",    "NeedlePickRL"),
    "GauzeRetrieve": ("surrol.tasks.gauze_retrieve_RL",   "GauzeRetrieve"),
    "PegTransfer":   ("surrol.tasks.peg_transfer_RL",     "PegTransferRL"),
    "MatchBoard":    ("surrol.tasks.match_board_RL",      "MatchBoard"),
    "PickAndPlace":  ("surrol.tasks.pick_and_place_RL",   "PickAndPlace"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="NeedlePick")
    ap.add_argument("--direction", choices=["fwd","bwd"], default="bwd")
    ap.add_argument("--iql-ckpt", type=Path, default=Path("checkpoints/iql/pick_v2_rel/iql.pt"))
    ap.add_argument("--reg-ckpt", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--replan-every", type=int, default=60)
    ap.add_argument("--pd-gain", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--render-every", type=int, default=2,
                    help="Capture 1 frame every N env steps (drops temporal resolution for smaller files).")
    ap.add_argument("--no-snap", action="store_true")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iql_ck = torch.load(args.iql_ckpt, map_location=device, weights_only=False)
    S, G, A, H = iql_ck["obs_dim"], iql_ck["goal_dim"], iql_ck["action_dim"], iql_ck["hidden"]
    pi = SplitActionPolicy(S, G, cont_dim=A-1, hidden=H).to(device).eval()
    pi.load_state_dict(iql_ck["pi"])
    reg, task_list, R = _load_reg(args.reg_ckpt, device)
    tid = task_list.index(args.task)

    mod, cls = TASK_REGISTRY[args.task]
    print(f"loading env (render_mode=None + EGL)...", flush=True)
    env = getattr(importlib.import_module(mod), cls)(render_mode=None)
    np.random.seed(args.seed); obs = env.reset()

    # Smoke-test: verify rgb_array render works
    try:
        test_frame = env.render(mode="rgb_array")
        print(f"render OK: frame shape {np.asarray(test_frame).shape}", flush=True)
    except Exception as e:
        print(f"env.render() failed: {e}", flush=True); raise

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

    def build_plan():
        plan = []; prev = np.zeros(5, dtype=np.float32)
        if args.direction == "fwd":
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

    use_roll = args.task in ("NeedlePick", "PegTransfer")
    frames = [env.render(mode="rgb_array")]
    total = 0; success = False
    t0 = time.time()

    while total < args.max_steps and not success:
        plan = build_plan()
        steps_since_plan = 0; need_replan = False
        for idx, sub in enumerate(plan):
            is_last = idx == len(plan) - 1
            ach_now = np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
            des_now = np.asarray(obs["desired_goal"], dtype=np.float32)[:3]
            jaw_sign = sub["jaw_sign"]
            feedback = "achieved" if is_last else "ee"
            if (not args.no_snap) and feedback == "achieved" and is_last:
                target_xyz = des_now.astype(np.float32)
            else:
                target_xyz = (ach_now + sub["dxyz"]).astype(np.float32)
            target_roll = sub["yaw"] if use_roll else None

            steps_this = 0
            while steps_this < 80 and total < args.max_steps:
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
                    a[3] = 0.0 if abs(dr) < 0.05 else float(np.clip(3.0 * dr, -0.3, 0.3))
                else:
                    dr = 0.0; a[3] = 0.0
                a[4] = jaw_sign
                a = np.clip(a, -1.0, 1.0)
                obs, _, env_done, info = env.step(a)
                total += 1; steps_this += 1; steps_since_plan += 1
                if total % args.render_every == 0:
                    frames.append(env.render(mode="rgb_array"))
                ee_now2 = (np.asarray(obs["achieved_goal"], dtype=np.float32)[:3]
                            if feedback == "achieved" else _pad(obs["observation"], S)[:3])
                d_xyz = float(np.linalg.norm(ee_now2 - target_xyz))
                roll_ok = target_roll is None or abs(dr) < 0.05
                if d_xyz < 0.003 and roll_ok:
                    ha = a.copy(); ha[3] = 0.0; ha[4] = jaw_sign
                    for _ in range(40 if jaw_sign < 0 else 10):
                        if total >= args.max_steps: break
                        obs, _, _, info = env.step(ha); total += 1
                        if total % args.render_every == 0:
                            frames.append(env.render(mode="rgb_array"))
                        if info.get("is_success"): success = True; break
                    break
                if info.get("is_success"): success = True; break
                if env_done or total >= args.max_steps: break
                if args.replan_every > 0 and steps_since_plan >= args.replan_every:
                    need_replan = True; break
            if success or total >= args.max_steps: break
            if need_replan: break
        if need_replan and not success:
            need_replan = False; continue
        break

    dt = time.time() - t0
    print(f"  success={success} env_steps={total} frames={len(frames)} wall={dt:.1f}s", flush=True)

    # Write MP4 via imageio (h264 via ffmpeg). Normalize frame dtype.
    frames_np = [np.asarray(f, dtype=np.uint8) for f in frames]
    imageio.mimsave(str(args.out), frames_np, fps=args.fps, codec="libx264", quality=7)
    print(f"wrote {args.out} ({len(frames_np)} frames at {args.fps} fps)", flush=True)


if __name__ == "__main__":
    main()

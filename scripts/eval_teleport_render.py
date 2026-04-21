"""Sim-privileged baseline. For each primitive, set gripper pose via
env.psm1.move + jaw toggle, render, encode -> z_subgoal. Compare to
LBP diffusion. This is NOT the paper method but is an honest upper
bound for subgoal quality (rendered subgoals are exactly what the
encoder's been trained on)."""
import argparse, importlib, json
from pathlib import Path
import numpy as np, torch, pybullet as p, cv2
from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder, seg_to_onehot
from bsp_surgical.models.dynamics import InverseDynamics
from surrol.utils.pybullet_utils import get_link_pose

def render(env, res=128):
    rgb = env.render("rgb_array"); h, w = rgb.shape[:2]
    _, _, _, depth, seg = p.getCameraImage(w, h, env._view_matrix, env._proj_matrix,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, renderer=p.ER_TINY_RENDERER)
    depth = np.asarray(depth).reshape(h, w).astype(np.float32)
    seg = np.asarray(seg).reshape(h, w).astype(np.int32)
    return (cv2.resize(rgb, (res, res), interpolation=cv2.INTER_AREA),
            cv2.resize(seg, (res, res), interpolation=cv2.INTER_NEAREST),
            cv2.resize(depth, (res, res), interpolation=cv2.INTER_AREA))

def encode(enc, rgb, seg, depth, device, num_seg):
    return enc(torch.from_numpy(rgb).permute(2,0,1).float().unsqueeze(0).to(device)/255.0,
               torch.from_numpy(seg_to_onehot(seg, num_seg)).unsqueeze(0).to(device),
               torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device))

def synthesize_pregrasp_z(env, enc, device, num_seg):
    """Teleport gripper to just-above-needle pose, render, encode."""
    obj_id = env.obj_id
    pos_obj, _ = get_link_pose(obj_id, env.obj_link1)
    target = np.array([pos_obj[0], pos_obj[1], pos_obj[2] + (-0.0007 + 0.0102) * env.SCALING])
    state = p.saveState()
    try:
        env.psm1.move(target)
        # jaw open for pre-grasp
        env.psm1.move_jaw(-0.5)
        for _ in range(3): p.stepSimulation()  # let pose settle but no control
        rgb, seg, depth = render(env)
        z = encode(enc, rgb, seg, depth, device, num_seg)
    finally:
        p.restoreState(state)
    return z

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="NeedlePick")
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--dynamics-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dyn = torch.load(args.dynamics_ckpt, map_location=device, weights_only=False)
    num_seg = dyn["num_seg_channels"]; feat = dyn["feature_dim"]; chunk = dyn["chunk_size"]
    jaw_binary = bool(dyn.get("jaw_is_binary", False))
    enc = RGBDSegEncoder(num_seg_channels=num_seg, resolution=128, feature_dim=feat).to(device)
    enc.load_state_dict(dyn["encoder"]); enc.eval()
    inv = InverseDynamics(latent_dim=feat, action_dim=5, hidden=dyn["inverse_hidden"], chunk_size=chunk).to(device)
    inv.load_state_dict(dyn["inverse"]); inv.eval()
    from surrol.tasks.needle_pick_RL_2 import NeedlePickRL
    env = NeedlePickRL(render_mode=None)
    successes, steps_c = [], []
    for i in range(args.num_episodes):
        # capture goal via oracle
        np.random.seed(args.seed + i)
        obs = env.reset()
        for _ in range(args.max_steps):
            a = env.get_oracle_action(obs); obs, _, d_, info = env.step(a)
            if info.get("is_success") or d_: break
        g = render(env)
        np.random.seed(args.seed + i); obs = env.reset()
        z_pregrasp = synthesize_pregrasp_z(env, enc, device, num_seg)
        z_g = encode(enc, *g, device, num_seg)
        wps = [z_pregrasp, z_g]
        per = max(1, args.max_steps // len(wps)); total=0; success=False
        for w in wps:
            t_h = 0
            while t_h < per and total < args.max_steps:
                rgb, seg, depth = render(env)
                z_now = encode(enc, rgb, seg, depth, device, num_seg)
                with torch.no_grad(): a = inv(z_now, w)
                if chunk > 1: c_np = a.squeeze(0).cpu().numpy()
                else: c_np = a.cpu().numpy().reshape(1, -1)
                for a_step in c_np:
                    ac = np.clip(a_step, -1.0, 1.0)
                    if jaw_binary: ac[-1] = 0.5 if a_step[-1] > 0 else -0.5
                    obs, _, d_, info = env.step(ac); total+=1; t_h+=1
                    if info.get("is_success"): success=True; break
                    if d_ or total>=args.max_steps: break
                if success or total>=args.max_steps: break
            if success or total>=args.max_steps: break
        successes.append(success); steps_c.append(total)
        print(f"  ep {i:02d} success={int(success)} steps={total}", flush=True)
    sr = float(np.mean(successes))
    print(f"teleport-render: {sum(successes)}/{args.num_episodes} = {sr:.1%}")
    with open(args.out_dir / "results.json", "w") as f:
        json.dump({"success_rate": sr, "per_episode_success": successes,
                   "per_episode_steps": steps_c}, f, indent=2)
if __name__=="__main__": main()

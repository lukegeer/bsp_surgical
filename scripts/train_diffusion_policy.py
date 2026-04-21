"""Train a goal-conditioned Diffusion Policy (Chi et al. RSS 2023) on our
SurRoL oracle demos.

Architecture: ConditionalUnet1D from the real-stanford/diffusion_policy repo.
We embed proprio + achieved_goal + desired_goal as global conditioning, and
the UNet denoises an action sequence of horizon H.

Input:
  obs_seq    : (T_obs=2, obs_dim=19) — most recent obs + previous obs
  ach        : (3,) current object position
  des        : (3,) goal
  (globals flattened to one vector per sample)

Target (denoising):
  action_seq : (horizon=8, action_dim=5) — future actions from oracle demos

This is the stock Diffusion Policy recipe for low-dim envs.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from bsp_surgical.external.dp_model.diffusion.conditional_unet1d import ConditionalUnet1D


class DemoDPDataset(Dataset):
    """Slide a window over each demo to produce (obs_context, action_seq) pairs.

    For each valid start index t in each demo:
      obs_ctx    = [obs[t-1], obs[t]]      (pad with obs[0] at start)
      action_seq = [a[t], a[t+1], ..., a[t+H-1]]
      ach        = achieved[t]
      des        = desired
    """
    def __init__(self, data_dirs, n_obs_steps=2, horizon=8, obs_dim=32, task_filter=None):
        self.rows = []
        self.n_obs_steps = n_obs_steps
        self.horizon = horizon
        for d in data_dirs:
            d = Path(d)
            if not d.is_dir(): continue
            for path in sorted(d.glob("ep_*.npz")):
                demo = np.load(path, allow_pickle=True)
                if not bool(demo["success"]): continue
                if task_filter and str(demo["task"]) not in task_filter: continue
                prop = demo["proprio"].astype(np.float32)
                ach  = demo["achieved"].astype(np.float32)
                des  = demo["desired"].astype(np.float32)
                acts = demo["actions"].astype(np.float32)
                if prop.shape[1] < obs_dim:
                    prop = np.pad(prop, ((0,0),(0,obs_dim-prop.shape[1])), mode="constant")
                elif prop.shape[1] > obs_dim:
                    prop = prop[:, :obs_dim]
                T = acts.shape[0]
                if T < horizon: continue
                for t in range(T - horizon + 1):
                    self.rows.append(dict(prop=prop[t], prev_prop=prop[max(0, t-1)],
                                           ach=ach[t][:3], des=des[:3],
                                           act=acts[t:t+horizon]))
        print(f"loaded {len(self.rows)} DP windows")

    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        obs_ctx = np.stack([r["prev_prop"], r["prop"]]).flatten()  # (n_obs_steps*obs_dim,)
        glob = np.concatenate([obs_ctx, r["ach"], r["des"]])        # (n_obs*obs_dim + 6,)
        return (torch.from_numpy(glob.astype(np.float32)),
                torch.from_numpy(r["act"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--task-filter", nargs="+", default=None,
                    help="Restrict to these task names (NeedlePick, etc.)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--obs-dim", type=int, default=32)
    ap.add_argument("--action-dim", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--n-obs-steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-train-timesteps", type=int, default=100)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ds = DemoDPDataset(args.data_dirs, args.n_obs_steps, args.horizon,
                        args.obs_dim, set(args.task_filter) if args.task_filter else None)
    n = len(ds); n_val = max(1, n // 20)
    perm = np.random.RandomState(0).permutation(n)
    tr = Subset(ds, perm[n_val:].tolist()); va = Subset(ds, perm[:n_val].tolist())
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=1, pin_memory=True)

    device = torch.device(args.device)
    global_cond_dim = args.n_obs_steps * args.obs_dim + 3 + 3
    model = ConditionalUnet1D(input_dim=args.action_dim,
                                global_cond_dim=global_cond_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"DiffusionPolicy UNet1D: {n_params:.2f}M params, global_cond_dim={global_cond_dim}")

    scheduler = DDPMScheduler(num_train_timesteps=args.num_train_timesteps,
                               beta_schedule="squaredcos_cap_v2",
                               clip_sample=True, prediction_type="epsilon")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tr_loss = 0; nb = 0
        for glob, act in tl:
            glob = glob.to(device); act = act.to(device)
            noise = torch.randn_like(act)
            bsz = act.shape[0]
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noisy_act = scheduler.add_noise(act, noise, timesteps)
            noise_pred = model(noisy_act, timesteps, global_cond=glob)
            loss = F.mse_loss(noise_pred, noise)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item(); nb += 1
        sched.step()
        model.eval(); va_loss = 0; vb = 0
        with torch.no_grad():
            for glob, act in vl:
                glob = glob.to(device); act = act.to(device)
                noise = torch.randn_like(act); bsz = act.shape[0]
                timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                noisy_act = scheduler.add_noise(act, noise, timesteps)
                noise_pred = model(noisy_act, timesteps, global_cond=glob)
                va_loss += F.mse_loss(noise_pred, noise).item(); vb += 1
        history.append(dict(epoch=ep, train=tr_loss/nb, val=va_loss/vb,
                            elapsed=time.time()-t0))
        if ep % 2 == 0 or ep == args.epochs - 1:
            print(f"ep {ep:3d} tr={history[-1]['train']:.5f} va={history[-1]['val']:.5f} "
                   f"({history[-1]['elapsed']:.0f}s)", flush=True)

    torch.save(dict(
        model=model.state_dict(),
        args=vars(args), history=history,
        global_cond_dim=global_cond_dim, action_dim=args.action_dim,
        horizon=args.horizon, n_obs_steps=args.n_obs_steps, obs_dim=args.obs_dim,
        num_train_timesteps=args.num_train_timesteps,
    ), args.out_dir / "dp.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, default=str, indent=2)
    print("done")


if __name__ == "__main__":
    main()

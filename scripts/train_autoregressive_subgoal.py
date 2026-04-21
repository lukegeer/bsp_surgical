"""Train AutoregressiveSubgoal on a unified subgoal dataset.

Loss breakdown:
  xyz_loss   : smooth L1 on (dx, dy, dz), weighted heavily (targets are
               sub-cm scale; we want sub-mm predictions).
  yaw_loss   : smooth L1 on yaw (absolute world-frame angle).
  jaw_loss   : BCE on sign(jaw) — binary: open vs close.
  done_loss  : BCE on done flag.
  feedback_loss : BCE on "use achieved as tracking signal" (derived from
               data: True if jaw was just closed i.e. we're holding an obj).

Training data comes from extract_subgoals.py which produces a single .npz
with rows merged across tasks.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


class SubgoalDS(Dataset):
    def __init__(self, npz_path: Path):
        d = np.load(npz_path, allow_pickle=True)
        self.obs       = d["obs"].astype(np.float32)
        self.achieved  = d["achieved"].astype(np.float32)
        self.desired   = d["desired"].astype(np.float32)
        self.sub_dxyz  = d["sub_dxyz"].astype(np.float32)
        self.sub_yaw   = d["sub_yaw"].astype(np.float32)
        self.sub_jaw   = d["sub_jaw"].astype(np.float32)
        self.done      = d["done"].astype(np.float32)
        self.step_k    = d["step_k"].astype(np.int64)
        self.prev_sub  = d["prev_subgoal"].astype(np.float32)
        self.task_id   = d["task_id"].astype(np.int64)
        self.task_list = list(d["task_list"])
        # "feedback" flag: whether the actuator should track achieved_goal
        # (object position) rather than end-effector position. This is only
        # true on the FINAL subgoal, where the task is "move the object to
        # its goal location." Everything else tracks ee. Aligns with the
        # `done` label — the last emitted subgoal is the transport step.
        self.feedback = self.done.copy()
        n = len(self.obs)
        print(f"loaded {n} rows, {len(self.task_list)} tasks")
        for i, t in enumerate(self.task_list):
            m = self.task_id == i
            print(f"  {t:<14} {int(m.sum()):>5} rows")

    def __len__(self): return len(self.obs)
    def __getitem__(self, i):
        return (
            torch.from_numpy(self.obs[i]),
            torch.from_numpy(self.achieved[i]),
            torch.from_numpy(self.desired[i]),
            torch.tensor(int(self.step_k[i]), dtype=torch.long),
            torch.from_numpy(self.prev_sub[i]),
            torch.tensor(int(self.task_id[i]), dtype=torch.long),
            torch.from_numpy(self.sub_dxyz[i]),
            torch.tensor(float(self.sub_yaw[i])),
            torch.tensor(float(self.sub_jaw[i])),
            torch.tensor(float(self.done[i])),
            torch.tensor(float(self.feedback[i])),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",      type=Path, required=True)
    ap.add_argument("--out-dir",   type=Path, required=True)
    ap.add_argument("--hidden",    type=int, default=256)
    ap.add_argument("--epochs",    type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr",        type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device",    default="cuda")
    ap.add_argument("--seed",      type=int, default=0)
    ap.add_argument("--xyz-weight", type=float, default=1000.0)
    ap.add_argument("--yaw-weight", type=float, default=1.0)
    ap.add_argument("--jaw-weight", type=float, default=1.0)
    ap.add_argument("--done-weight", type=float, default=1.0)
    ap.add_argument("--feedback-weight", type=float, default=0.5)
    ap.add_argument("--num-blocks", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ds = SubgoalDS(args.data)
    n = len(ds); n_val = max(1, n // 20)
    perm = np.random.RandomState(0).permutation(n)
    tr = Subset(ds, perm[n_val:].tolist()); va = Subset(ds, perm[:n_val].tolist())
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=1, pin_memory=True)

    device = torch.device(args.device)
    model = AutoregressiveSubgoal(proprio_dim=ds.obs.shape[1],
                                    num_tasks=len(ds.task_list),
                                    hidden=args.hidden,
                                    dropout=args.dropout,
                                    num_blocks=args.num_blocks).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"model params: {nparams/1e6:.2f}M  (hidden={args.hidden} blocks={args.num_blocks} dropout={args.dropout})")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def run_loss(batch, train):
        obs, ach, des, step_k, prev, task_id, dxyz, yaw, jaw, done, fb = [b.to(device) for b in batch]
        pred = model(obs, ach, des, step_k, prev, task_id)
        l_xyz  = F.smooth_l1_loss(pred[..., 0:3], dxyz)
        l_yaw  = F.smooth_l1_loss(pred[..., 3], yaw)
        # Binary targets for jaw: +1 if positive, 0 if negative. Use BCE with
        # logits. Shift to {0,1}: jaw_bin = (jaw > 0).float().
        jaw_bin = (jaw > 0).float()
        l_jaw  = F.binary_cross_entropy_with_logits(pred[..., 4], jaw_bin)
        l_done = F.binary_cross_entropy_with_logits(pred[..., 5], done)
        l_fb   = F.binary_cross_entropy_with_logits(pred[..., 6], fb)
        total  = (args.xyz_weight * l_xyz + args.yaw_weight * l_yaw
                  + args.jaw_weight * l_jaw + args.done_weight * l_done
                  + args.feedback_weight * l_fb)
        return total, dict(xyz=l_xyz.item(), yaw=l_yaw.item(),
                            jaw=l_jaw.item(), done=l_done.item(), fb=l_fb.item())

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tr_total = 0; nb = 0; tr_parts = {}
        for batch in tl:
            loss, parts = run_loss(batch, train=True)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_total += loss.item(); nb += 1
            for k, v in parts.items(): tr_parts[k] = tr_parts.get(k, 0) + v
        sched.step()
        model.eval(); va_total = 0; vb = 0; va_parts = {}
        with torch.no_grad():
            for batch in vl:
                loss, parts = run_loss(batch, train=False)
                va_total += loss.item(); vb += 1
                for k, v in parts.items(): va_parts[k] = va_parts.get(k, 0) + v
        row = dict(epoch=ep, train=tr_total/nb, val=va_total/vb,
                    elapsed=time.time()-t0,
                    **{f"tr_{k}": v/nb for k,v in tr_parts.items()},
                    **{f"va_{k}": v/vb for k,v in va_parts.items()})
        history.append(row)
        if ep % 20 == 0 or ep == args.epochs - 1:
            print(f"ep {ep:3d} tr={row['train']:.4f} va={row['val']:.4f} "
                   f"xyz={row['va_xyz']:.5f} yaw={row['va_yaw']:.3f} "
                   f"jaw={row['va_jaw']:.3f} done={row['va_done']:.3f}",
                   flush=True)

    torch.save(dict(
        model=model.state_dict(), hidden=args.hidden, obs_dim=ds.obs.shape[1],
        num_blocks=args.num_blocks, dropout=args.dropout,
        task_list=ds.task_list, args=vars(args), history=history,
    ), args.out_dir / "ar_subgoal.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, default=str, indent=2)
    print("done")


if __name__ == "__main__":
    main()

"""Train the bisection midpoint model on demo-derived (left, right, mid)
triples.

Losses:
  xyz_loss (smooth L1, weighted high)
  yaw_loss (smooth L1)
  jaw_loss (BCE on sign of jaw)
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

from bsp_surgical.models.bisection import BisectionModel


class BisectionDS(Dataset):
    def __init__(self, npz_path: Path):
        d = np.load(npz_path, allow_pickle=True)
        self.left    = d["left"].astype(np.float32)
        self.right   = d["right"].astype(np.float32)
        self.mid     = d["midpoint"].astype(np.float32)
        self.desired = d["desired"].astype(np.float32)
        self.task_id = d["task_id"].astype(np.int64)
        self.task_list = list(d["task_list"])
        n = len(self.left)
        print(f"loaded {n} bisection rows, {len(self.task_list)} tasks")
        for i, t in enumerate(self.task_list):
            m = self.task_id == i
            print(f"  {t:<14} {int(m.sum()):>5} rows")

    def __len__(self): return len(self.left)
    def __getitem__(self, i):
        return (torch.from_numpy(self.left[i]),
                torch.from_numpy(self.right[i]),
                torch.from_numpy(self.desired[i]),
                torch.tensor(int(self.task_id[i]), dtype=torch.long),
                torch.from_numpy(self.mid[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--xyz-weight", type=float, default=1000.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ds = BisectionDS(args.data)
    n = len(ds); n_val = max(1, n // 20)
    perm = np.random.RandomState(0).permutation(n)
    tr = Subset(ds, perm[n_val:].tolist()); va = Subset(ds, perm[:n_val].tolist())
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=1, pin_memory=True)

    device = torch.device(args.device)
    model = BisectionModel(state_dim=5, num_tasks=len(ds.task_list),
                             hidden=args.hidden, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def loss_fn(batch):
        left, right, des, tid, mid = [b.to(device) for b in batch]
        pred = model(left, right, des, tid)
        l_xyz = F.smooth_l1_loss(pred[:, :3], mid[:, :3])
        l_yaw = F.smooth_l1_loss(pred[:, 3], mid[:, 3])
        jaw_bin = (mid[:, 4] > 0).float()
        l_jaw = F.binary_cross_entropy_with_logits(pred[:, 4], jaw_bin)
        total = args.xyz_weight * l_xyz + l_yaw + l_jaw
        return total, l_xyz.item()

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tr_total = 0; nb = 0; tr_xyz = 0
        for batch in tl:
            loss, xyz = loss_fn(batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_total += loss.item(); nb += 1; tr_xyz += xyz
        sched.step()
        model.eval(); va_total = 0; vb = 0; va_xyz = 0
        with torch.no_grad():
            for batch in vl:
                loss, xyz = loss_fn(batch)
                va_total += loss.item(); vb += 1; va_xyz += xyz
        history.append(dict(epoch=ep, train=tr_total/nb, val=va_total/vb,
                            va_xyz=va_xyz/vb, elapsed=time.time()-t0))
        if ep % 10 == 0 or ep == args.epochs - 1:
            h = history[-1]
            print(f"ep {ep:3d} tr={h['train']:.3f} va={h['val']:.3f} xyz={h['va_xyz']:.6f} ({h['elapsed']:.0f}s)", flush=True)

    torch.save(dict(
        model=model.state_dict(),
        hidden=args.hidden, state_dim=5, num_tasks=len(ds.task_list),
        task_list=ds.task_list, args=vars(args), history=history,
        dropout=args.dropout,
    ), args.out_dir / "bisection.pt")
    print("done")


if __name__ == "__main__":
    main()

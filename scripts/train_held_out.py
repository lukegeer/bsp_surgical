"""Train AR subgoal regressor with ONE task held out.

Trains on N-1 tasks. Held-out task is excluded from the dataset. The model
still has an output head for every task (so at inference we can query with
the held-out task_id), but that head never sees gradient — it relies on
the shared encoder's transfer.

This is the "zero-shot generalization" test: can a regressor trained on 4
tasks emit a reasonable plan for a 5th task it has never seen demos of?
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

from bsp_surgical.models.autoregressive_subgoal import AutoregressiveSubgoal


class SubgoalDS(Dataset):
    def __init__(self, npz_path: Path, held_out_task: str | None = None):
        d = np.load(npz_path, allow_pickle=True)
        self.task_list = list(d["task_list"])
        mask = np.ones(len(d["obs"]), dtype=bool)
        if held_out_task is not None:
            if held_out_task not in self.task_list:
                raise SystemExit(f"held_out={held_out_task} not in {self.task_list}")
            ho_id = self.task_list.index(held_out_task)
            mask = d["task_id"] != ho_id
        self.obs       = d["obs"][mask].astype(np.float32)
        self.achieved  = d["achieved"][mask].astype(np.float32)
        self.desired   = d["desired"][mask].astype(np.float32)
        self.sub_dxyz  = d["sub_dxyz"][mask].astype(np.float32)
        self.sub_yaw   = d["sub_yaw"][mask].astype(np.float32)
        self.sub_jaw   = d["sub_jaw"][mask].astype(np.float32)
        self.done      = d["done"][mask].astype(np.float32)
        self.step_k    = d["step_k"][mask].astype(np.int64)
        self.prev_sub  = d["prev_subgoal"][mask].astype(np.float32)
        self.task_id   = d["task_id"][mask].astype(np.int64)
        self.feedback  = self.done.copy()  # same heuristic as the base trainer
        print(f"loaded {len(self.obs)} rows (held-out: {held_out_task})")
        for i, t in enumerate(self.task_list):
            m = self.task_id == i
            flag = "  [HELD OUT]" if t == held_out_task else ""
            print(f"  {t:<14} {int(m.sum()):>5} rows{flag}")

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
    ap.add_argument("--held-out",  type=str,  required=True,
                    help="Task name to hold out from training.")
    ap.add_argument("--out-dir",   type=Path, required=True)
    ap.add_argument("--hidden",    type=int, default=512)
    ap.add_argument("--epochs",    type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr",        type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device",    default="cuda")
    ap.add_argument("--seed",      type=int, default=0)
    ap.add_argument("--xyz-weight", type=float, default=10000.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ds = SubgoalDS(args.data, held_out_task=args.held_out)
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
                                    dropout=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def run_loss(batch):
        obs, ach, des, step_k, prev, task_id, dxyz, yaw, jaw, done, fb = [b.to(device) for b in batch]
        pred = model(obs, ach, des, step_k, prev, task_id)
        l_xyz = F.smooth_l1_loss(pred[..., 0:3], dxyz)
        l_yaw = F.smooth_l1_loss(pred[..., 3], yaw)
        jaw_bin = (jaw > 0).float()
        l_jaw = F.binary_cross_entropy_with_logits(pred[..., 4], jaw_bin)
        l_done = F.binary_cross_entropy_with_logits(pred[..., 5], done)
        l_fb  = F.binary_cross_entropy_with_logits(pred[..., 6], fb)
        total = args.xyz_weight * l_xyz + l_yaw + l_jaw + l_done + 0.5 * l_fb
        return total, l_xyz.item()

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tr_total = 0; nb = 0; tr_xyz_raw = 0
        for batch in tl:
            loss, xyz_raw = run_loss(batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_total += loss.item(); nb += 1; tr_xyz_raw += xyz_raw
        sched.step()
        model.eval(); va_total = 0; vb = 0; va_xyz_raw = 0
        with torch.no_grad():
            for batch in vl:
                loss, xyz_raw = run_loss(batch)
                va_total += loss.item(); vb += 1; va_xyz_raw += xyz_raw
        history.append(dict(epoch=ep, train=tr_total/nb, val=va_total/vb,
                            tr_xyz=tr_xyz_raw/nb, va_xyz=va_xyz_raw/vb,
                            elapsed=time.time()-t0))
        if ep % 20 == 0 or ep == args.epochs - 1:
            h = history[-1]
            print(f"ep {ep:3d} tr={h['train']:.3f} va={h['val']:.3f} xyz={h['va_xyz']:.6f}", flush=True)

    torch.save(dict(
        model=model.state_dict(), hidden=args.hidden, obs_dim=ds.obs.shape[1],
        task_list=ds.task_list, held_out=args.held_out, args=vars(args),
        history=history,
    ), args.out_dir / "ar_subgoal.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, default=str, indent=2)
    print(f"done, held-out={args.held_out}")


if __name__ == "__main__":
    main()

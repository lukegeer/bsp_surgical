"""Behavior cloning from proprio alone. Sanity check: does a 2-layer MLP
mapping 19-d proprio -> 5-d action solve NeedlePick? If yes, the task is
fundamentally solvable with the data we have; LBP must beat this baseline
to be worth the complexity.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from bsp_surgical.data.io import load_trajectory


class ProprioBCDataset(Dataset):
    """obs (19-d) + terminal desired_goal (3-d) -> action. desired_goal is
    the gripper-target xy + lift height stored as achieved_goal at the
    terminal frame (proxy for the env's desired_goal, which we don't log
    directly)."""
    def __init__(self, data_dirs: list[Path]):
        self.items = []
        for d in data_dirs:
            for ep in sorted(d.glob("ep_*.npz")):
                t = load_trajectory(ep)
                # terminal achieved_goal is observation[7:10] at last frame
                # (needle position at end = ~ desired_goal since oracle always succeeds)
                terminal_prop = t.proprioception[-1]
                goal = terminal_prop[7:10].astype(np.float32)
                for i in range(t.num_transitions):
                    obs_vec = np.concatenate([
                        t.proprioception[i].astype(np.float32),
                        goal,
                    ])
                    self.items.append((obs_vec, t.actions[i]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, a = self.items[i]
        return torch.from_numpy(p.astype(np.float32)), torch.from_numpy(a.astype(np.float32))


class ProprioPolicy(nn.Module):
    def __init__(self, proprio_dim=22, action_dim=5, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(proprio_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, p):
        return self.net(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--jaw-pos-weight", type=float, default=3.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    ds = ProprioBCDataset(args.data_dirs)
    print(f"{len(ds)} transitions")
    n = len(ds); n_val = n // 5
    perm = np.random.RandomState(0).permutation(n)
    tr_idx, va_idx = perm[n_val:].tolist(), perm[:n_val].tolist()
    from torch.utils.data import Subset
    tr = Subset(ds, tr_idx); va = Subset(ds, va_idx)
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=2)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=2)

    policy = ProprioPolicy().to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-3)
    pos_weight = torch.tensor([args.jaw_pos_weight], device=device)
    history = []
    for ep in range(args.epochs):
        policy.train(); tl_loss=0; n_b=0
        for p, a in tl:
            p,a = p.to(device), a.to(device)
            pred = policy(p)
            xyz_loss = torch.nn.functional.smooth_l1_loss(pred[:, :4], a[:, :4])
            # jaw is binary (-0.5 / +0.5) — BCE with logits on sign
            jaw_target = (a[:, 4] < 0).float()  # 1 = close (-0.5), 0 = open (+0.5)
            jaw_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                -pred[:, 4], jaw_target, pos_weight=pos_weight)  # predict -logit so sign matches
            loss = xyz_loss + jaw_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tl_loss += loss.item(); n_b += 1
        policy.eval(); vl_loss=0; v_b=0
        with torch.no_grad():
            for p, a in vl:
                p,a = p.to(device), a.to(device)
                pred = policy(p)
                xyz_loss = torch.nn.functional.smooth_l1_loss(pred[:, :4], a[:, :4])
                jaw_target = (a[:, 4] < 0).float()
                jaw_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    -pred[:, 4], jaw_target, pos_weight=pos_weight)
                vl_loss += (xyz_loss + jaw_loss).item(); v_b += 1
        print(f"ep {ep:2d} train={tl_loss/n_b:.4f} val={vl_loss/v_b:.4f}")
        history.append({"epoch": ep, "train": tl_loss/n_b, "val": vl_loss/v_b})
        torch.save({"policy": policy.state_dict(), "history": history},
                   args.out_dir / "bc_proprio.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("done")


if __name__ == "__main__":
    main()

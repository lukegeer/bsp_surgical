"""Train one IQL actuator per primitive/phase.

Usage:
  python scripts/train_iql_per_phase.py \\
    --data-dirs  data/needle_pick_var  data/needle_pick_var2 \\
    --phase-dirs experiments/phases_var experiments/phases_var2 \\
    --phases approach_needle grasp_needle lift_to_goal \\
    --out-dir checkpoints/iql/pick_phases_v1 --epochs 40
"""
from __future__ import annotations
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from bsp_surgical.models.iql import (
    ValueNet, TwinQNet, SplitActionPolicy, expectile_loss,
)
from bsp_surgical.training.phase_iql_dataset import PhaseConditionedTransitions


def train_one_phase(phase: str, args) -> dict:
    device = torch.device(args.device)
    ds = PhaseConditionedTransitions(
        args.data_dirs, args.phase_dirs, phase,
        obs_dim=args.obs_dim, eps=args.eps, ee_noise_std=args.ee_noise_std,
    )
    print(f"[{phase}] {len(ds.episodes)} eps, {len(ds)} transitions")
    if len(ds) < 100:
        print(f"  WARNING: very few transitions — phase is likely short-lived.")

    n = len(ds); n_val = max(1, n // 20)
    perm = np.random.RandomState(0).permutation(n)
    tr = Subset(ds, perm[n_val:].tolist())
    va = Subset(ds, perm[:n_val].tolist())
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True,
                    persistent_workers=args.num_workers > 0, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=2, pin_memory=True)

    S, G, A = args.obs_dim, 4, 5
    V  = ValueNet(S, G, args.hidden).to(device)
    Q  = TwinQNet(S, G, A, args.hidden).to(device)
    Qt = copy.deepcopy(Q).to(device).eval()
    for p_ in Qt.parameters(): p_.requires_grad_(False)
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=args.hidden).to(device)

    opt_v  = torch.optim.AdamW(V.parameters(),  lr=args.lr, weight_decay=1e-4)
    opt_q  = torch.optim.AdamW(Q.parameters(),  lr=args.lr, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(pi.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        V.train(); Q.train(); pi.train()
        tv, tq, tpi, n_b = 0.0, 0.0, 0.0, 0
        for s, g, a, r, s2, d in tl:
            s  = s.to(device,  non_blocking=True); g  = g.to(device,  non_blocking=True)
            a  = a.to(device,  non_blocking=True); r  = r.to(device,  non_blocking=True)
            s2 = s2.to(device, non_blocking=True); d  = d.to(device,  non_blocking=True)

            with torch.no_grad():
                q_target = Qt.q_min(s, g, a)
            lv = expectile_loss(V(s, g), q_target, args.tau)
            opt_v.zero_grad(); lv.backward()
            torch.nn.utils.clip_grad_norm_(V.parameters(), 1.0); opt_v.step()

            with torch.no_grad():
                q_td = r + args.gamma * (1.0 - d) * V(s2, g)
            q1, q2 = Q(s, g, a)
            lq = 0.5 * (F.mse_loss(q1, q_td) + F.mse_loss(q2, q_td))
            opt_q.zero_grad(); lq.backward()
            torch.nn.utils.clip_grad_norm_(Q.parameters(), 1.0); opt_q.step()

            with torch.no_grad():
                adv = Qt.q_min(s, g, a) - V(s, g)
                w = torch.clamp((adv * args.beta).exp(), max=100.0)
            lpi = -(w * pi.log_prob(s, g, a)).mean()
            opt_pi.zero_grad(); lpi.backward()
            torch.nn.utils.clip_grad_norm_(pi.parameters(), 1.0); opt_pi.step()

            with torch.no_grad():
                for p_, pt_ in zip(Q.parameters(), Qt.parameters()):
                    pt_.data.mul_(args.polyak).add_(p_.data, alpha=1 - args.polyak)
            tv += lv.item(); tq += lq.item(); tpi += lpi.item(); n_b += 1

        V.eval(); Q.eval(); pi.eval()
        vloss = 0.0; v_b = 0
        with torch.no_grad():
            for s, g, a, r, s2, d in vl:
                s=s.to(device); g=g.to(device); a=a.to(device)
                mu, _, jl = pi(s, g)
                xyz_err = F.smooth_l1_loss(mu, a[:, :4])
                jaw_acc = ((jl > 0) == (a[:, 4] < 0)).float().mean()
                vloss += (xyz_err - torch.log(jaw_acc + 1e-6)).item(); v_b += 1
        row = {"epoch": ep, "V": tv/n_b, "Q": tq/n_b, "pi": tpi/n_b,
               "val": vloss/v_b, "elapsed": time.time() - t0}
        history.append(row)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  [{phase}] ep {ep:2d} V={row['V']:.4f} Q={row['Q']:.4f} "
                  f"pi={row['pi']:.3f} val={row['val']:.4f} ({row['elapsed']:.0f}s)",
                  flush=True)

    ckpt = {
        "V": V.state_dict(), "Q": Q.state_dict(), "Qt": Qt.state_dict(),
        "pi": pi.state_dict(),
        "obs_dim": args.obs_dim, "goal_dim": 4, "action_dim": 5,
        "hidden": args.hidden, "phase": phase,
        "history": history, "args": vars(args),
    }
    return ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--phase-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--phases", nargs="+",
                    default=["approach_needle", "grasp_needle", "lift_to_goal"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--obs-dim", type=int, default=19)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--polyak", type=float, default=0.995)
    ap.add_argument("--eps", type=float, default=0.012)
    ap.add_argument("--ee-noise-std", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    assert len(args.data_dirs) == len(args.phase_dirs), \
        "match data_dirs and phase_dirs"

    for phase in args.phases:
        print(f"\n=== training {phase} ===")
        ckpt = train_one_phase(phase, args)
        out = args.out_dir / f"iql_{phase}.pt"
        torch.save(ckpt, out)
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()

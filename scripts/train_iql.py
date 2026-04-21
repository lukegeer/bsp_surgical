"""Train goal-conditioned IQL on proprio transitions.

Usage:
  python scripts/train_iql.py \\
    --data-dirs data/needle_pick_var data/needle_pick_var2 data/needle_pick_sd \\
    --out-dir checkpoints/iql/pick_v1 \\
    --epochs 40
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from bsp_surgical.models.iql import (
    ValueNet, TwinQNet, SplitActionPolicy, expectile_loss,
)
from bsp_surgical.training.goal_iql_dataset import GoalConditionedTransitions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--obs-dim", type=int, default=19)
    ap.add_argument("--goal-dim", type=int, default=4, help="3 xyz + 1 jaw")
    ap.add_argument("--action-dim", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.9,
                    help="IQL expectile — higher puts more weight on better-than-avg actions.")
    ap.add_argument("--beta", type=float, default=3.0,
                    help="Temperature for advantage-weighted BC. Higher => more exploitation.")
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--polyak", type=float, default=0.995,
                    help="Target Q network EMA rate.")
    ap.add_argument("--eps", type=float, default=0.012,
                    help="Reward success radius in metres.")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ee-noise-std", type=float, default=0.0,
                    help="Gaussian noise std added to ee xyz in training states "
                         "(metres). 0.02 = 2 cm. Teaches the policy to produce "
                         "oracle-like actions from perturbed / past-goal states "
                         "so we don't need a PD crutch at inference.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ds = GoalConditionedTransitions(
        args.data_dirs, obs_dim=args.obs_dim, eps=args.eps, gamma=args.gamma,
        ee_noise_std=args.ee_noise_std,
    )
    print(f"loaded {len(ds.episodes)} episodes, {len(ds)} transitions")
    n = len(ds); n_val = max(1, n // 20)
    perm = np.random.RandomState(0).permutation(n)
    tr = Subset(ds, perm[n_val:].tolist())
    va = Subset(ds, perm[:n_val].tolist())
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=2, pin_memory=True)

    S, G, A = args.obs_dim, args.goal_dim, args.action_dim
    V  = ValueNet(S, G, args.hidden, args.dropout).to(device)
    Q  = TwinQNet(S, G, A, args.hidden, args.dropout).to(device)
    Qt = copy.deepcopy(Q).to(device).eval()  # target Q
    for p in Qt.parameters(): p.requires_grad_(False)
    pi = SplitActionPolicy(S, G, cont_dim=A - 1, hidden=args.hidden, dropout=args.dropout).to(device)

    opt_v  = torch.optim.AdamW(V.parameters(),  lr=args.lr, weight_decay=1e-4)
    opt_q  = torch.optim.AdamW(Q.parameters(),  lr=args.lr, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(pi.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        V.train(); Q.train(); pi.train()
        tv, tq, tpi, n_b = 0.0, 0.0, 0.0, 0
        for s, g, a, r, s2, d in tl:
            s = s.to(device, non_blocking=True); g = g.to(device, non_blocking=True)
            a = a.to(device, non_blocking=True); r = r.to(device, non_blocking=True)
            s2 = s2.to(device, non_blocking=True); d = d.to(device, non_blocking=True)

            # --- V update: expectile regression toward min target Q
            with torch.no_grad():
                q_target = Qt.q_min(s, g, a)
            v_pred = V(s, g)
            lv = expectile_loss(v_pred, q_target, args.tau)
            opt_v.zero_grad(); lv.backward()
            torch.nn.utils.clip_grad_norm_(V.parameters(), 1.0)
            opt_v.step()

            # --- Q update: TD using V(s', g) as target
            with torch.no_grad():
                v_next = V(s2, g)
                q_td = r + args.gamma * (1.0 - d) * v_next
            q1, q2 = Q(s, g, a)
            lq = 0.5 * (F.mse_loss(q1, q_td) + F.mse_loss(q2, q_td))
            opt_q.zero_grad(); lq.backward()
            torch.nn.utils.clip_grad_norm_(Q.parameters(), 1.0)
            opt_q.step()

            # --- Policy: advantage-weighted log-likelihood
            with torch.no_grad():
                adv = Qt.q_min(s, g, a) - V(s, g)
                w = torch.clamp((adv * args.beta).exp(), max=100.0)
            log_p = pi.log_prob(s, g, a)
            lpi = -(w * log_p).mean()
            opt_pi.zero_grad(); lpi.backward()
            torch.nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
            opt_pi.step()

            # --- Polyak target Q update
            with torch.no_grad():
                for p, pt in zip(Q.parameters(), Qt.parameters()):
                    pt.data.mul_(args.polyak).add_(p.data, alpha=1 - args.polyak)

            tv += lv.item(); tq += lq.item(); tpi += lpi.item(); n_b += 1

        # --- val loss (BC-equivalent on policy for sanity)
        V.eval(); Q.eval(); pi.eval()
        vloss = 0.0; v_b = 0
        with torch.no_grad():
            for s, g, a, r, s2, d in vl:
                s=s.to(device); g=g.to(device); a=a.to(device)
                mu, log_std, jl = pi(s, g)
                xyz_err = F.smooth_l1_loss(mu, a[:, :4])
                jaw_acc = ((jl > 0) == (a[:, 4] < 0)).float().mean()
                vloss += (xyz_err - torch.log(jaw_acc + 1e-6)).item(); v_b += 1

        row = {
            "epoch": ep,
            "V_loss": tv / n_b, "Q_loss": tq / n_b, "pi_loss": tpi / n_b,
            "val_score": vloss / v_b,
            "elapsed": time.time() - t0,
        }
        history.append(row)
        print(f"ep {ep:2d} V={row['V_loss']:.4f} Q={row['Q_loss']:.4f} "
              f"pi={row['pi_loss']:.4f} val={row['val_score']:.4f} "
              f"({row['elapsed']:.0f}s)", flush=True)

        torch.save({
            "V": V.state_dict(), "Q": Q.state_dict(),
            "pi": pi.state_dict(), "Qt": Qt.state_dict(),
            "args": vars(args), "history": history,
            "obs_dim": args.obs_dim, "goal_dim": args.goal_dim,
            "action_dim": args.action_dim, "hidden": args.hidden,
        }, args.out_dir / "iql.pt")

    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2, default=str)
    print("done")


if __name__ == "__main__":
    main()

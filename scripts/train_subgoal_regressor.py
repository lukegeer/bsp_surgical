"""Train a subgoal regressor: (proprio_start, phase_id) → (target_xyz, target_roll).

Takes oracle episodes with phase labels from label_phases.py. For each
episode's 3 labelled phases, synthesises a 4th "descend_to_grasp" phase
as an intermediate step between approach end and grasp end (same xyz as
grasp but ee-roll target).

Training targets per phase:
  approach_needle   → ee_xyz at phase-end   + GRIPPER_Z_OFFSET_APPROACH (0.01 above grasp-z)
                      + target_roll = ee_roll at phase-end (or close_frame - 1)
  descend_to_grasp  → ee_xyz at grasp close_frame (= needle_tip + 0.0477 z)
                      + target_roll at close_frame
  grasp_needle      → same xyz as descend_to_grasp; same roll
  lift_to_goal      → achieved_goal[13:16] at episode end; roll uncontrolled (output ignored)

All targets read from oracle proprio — no hand formula used at train
time, no hand formula at test time.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from bsp_surgical.data.io import load_trajectory
from bsp_surgical.models.subgoal_regressor import SubgoalRegressor, PHASE_TO_ID


class SubgoalRegressionDataset(Dataset):
    def __init__(self, data_dirs, phase_dirs, obs_dim: int = 19):
        self.rows = []
        for data_dir, phase_dir in zip(data_dirs, phase_dirs):
            data_dir = Path(data_dir); phase_dir = Path(phase_dir)
            for ep in sorted(data_dir.glob("ep_*.npz")):
                pf = phase_dir / f"{ep.stem}.json"
                if not pf.exists(): continue
                t = load_trajectory(ep)
                if t.proprioception is None: continue
                prop = t.proprioception.astype(np.float32)
                if prop.shape[1] < obs_dim:
                    prop = np.concatenate([prop, np.zeros((prop.shape[0], obs_dim-prop.shape[1]), dtype=np.float32)], axis=1)
                elif prop.shape[1] > obs_dim:
                    prop = prop[:, :obs_dim]
                labels = json.loads(pf.read_text())["phases"]
                lift_end_idx = None
                approach_end_idx = None
                for name, end in labels:
                    if name == "lift_to_goal":    lift_end_idx = int(end)
                    if name == "approach_needle": approach_end_idx = int(end)
                if lift_end_idx is None or approach_end_idx is None: continue

                # Derive the jaw-close frame directly from actions —
                # phase labels' grasp_end = close_idx + 2 (post-close
                # settle), so its proprio is already partway through the
                # lift. Use close_idx itself for the grasp pose.
                actions = t.actions
                jaws = actions[:, -1]
                if not (jaws < 0).any(): continue
                close_idx = int(np.argmax(jaws < 0))
                if close_idx < 2: continue

                T = prop.shape[0]
                lift_end_idx = min(lift_end_idx, T - 1)
                close_idx    = min(close_idx,    T - 1)

                start_proprio = prop[0]

                def _target(idx, use_achieved=False):
                    """Return (target_xyz_RELATIVE_to_start_achieved_goal, target_roll).

                    Residual target makes learning trivial: for grasp, the
                    correct output is (0, 0, 0.0477) regardless of where
                    the needle sits in the workspace. At inference the
                    caller adds `start_proprio[13:16]` back.
                    """
                    ach_start = prop[0, 13:16]
                    if use_achieved:
                        rel = prop[idx, 13:16] - ach_start
                    else:
                        rel = prop[idx, :3] - ach_start
                    return np.concatenate([rel, [prop[idx, 5]]], dtype=np.float32)

                # approach: close_idx-9 is the oracle's natural hover frame
                #   (dz ≈ 72mm above needle, std=0 across episodes). Earlier
                #   attempts used close_idx-1 (at grasp height) and the
                #   phase-label's approach_end (also at grasp height); both
                #   skipped the hover and caused gripper to collide with
                #   the needle during the single-shot descent.
                # descend_to_grasp + grasp: the jaw-close frame itself
                # lift: end of episode (achieved_goal reached desired_goal)
                approach_idx = max(0, min(close_idx - 9, T - 1))
                self.rows.append((start_proprio, PHASE_TO_ID["approach_needle"],
                                   _target(approach_idx)))
                self.rows.append((start_proprio, PHASE_TO_ID["descend_to_grasp"],
                                   _target(close_idx)))
                self.rows.append((start_proprio, PHASE_TO_ID["grasp_needle"],
                                   _target(close_idx)))
                self.rows.append((start_proprio, PHASE_TO_ID["lift_to_goal"],
                                   _target(lift_end_idx, use_achieved=True)))

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        p, ph, y = self.rows[i]
        return (torch.from_numpy(p),
                torch.tensor(ph, dtype=torch.long),
                torch.from_numpy(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs",  type=Path, nargs="+", required=True)
    ap.add_argument("--phase-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir",    type=Path, required=True)
    ap.add_argument("--obs-dim",    type=int, default=19)
    ap.add_argument("--hidden",     type=int, default=256)
    ap.add_argument("--epochs",     type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr",         type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device",     default="cuda")
    ap.add_argument("--seed",       type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ds = SubgoalRegressionDataset(args.data_dirs, args.phase_dirs, args.obs_dim)
    print(f"{len(ds)} training rows")
    n = len(ds); n_val = max(1, n // 20)
    perm = np.random.RandomState(0).permutation(n)
    tr = Subset(ds, perm[n_val:].tolist())
    va = Subset(ds, perm[:n_val].tolist())
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(va, batch_size=args.batch_size, num_workers=1, pin_memory=True)

    device = torch.device(args.device)
    model = SubgoalRegressor(proprio_dim=args.obs_dim, num_phases=4,
                              hidden=args.hidden, output_dim=4,
                              dropout=0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    history = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tr_loss = 0; nb = 0
        for p, ph, y in tl:
            p = p.to(device); ph = ph.to(device); y = y.to(device)
            pred = model(p, ph)
            # Scale up xyz loss — those are in metres (0.05-scale) while
            # roll is in radians (~1-scale), so naive MSE is dominated
            # by roll. We care more about xyz precision (sub-cm) than
            # roll precision (deg). Weight xyz 100× to compensate.
            xyz_loss  = F.smooth_l1_loss(pred[:, :3], y[:, :3])
            roll_loss = F.smooth_l1_loss(pred[:,  3], y[:,  3])
            loss = 100.0 * xyz_loss + 0.1 * roll_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item(); nb += 1
        model.eval(); vl_loss = 0; vb = 0
        with torch.no_grad():
            for p, ph, y in vl:
                p = p.to(device); ph = ph.to(device); y = y.to(device)
                vl_loss += F.smooth_l1_loss(model(p, ph), y).item(); vb += 1
        row = {"epoch": ep, "train": tr_loss/nb, "val": vl_loss/vb,
               "elapsed": time.time()-t0}
        history.append(row)
        print(f"ep {ep:2d} train={row['train']:.5f} val={row['val']:.5f} ({row['elapsed']:.0f}s)",
              flush=True)

    torch.save({
        "model": model.state_dict(),
        "obs_dim": args.obs_dim, "hidden": args.hidden, "output_dim": 4,
        "phase_to_id": PHASE_TO_ID, "history": history, "args": vars(args),
    }, args.out_dir / "subgoal_reg.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2, default=str)
    print("done")


if __name__ == "__main__":
    main()

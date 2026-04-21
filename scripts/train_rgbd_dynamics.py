"""End-to-end train the RGBDSegEncoder + InverseDynamics jointly on
segmentation+depth trajectories. No DINOv2, no precomputed features —
encoder is trained.

Example:
    python scripts/train_rgbd_dynamics.py \\
        --data-dir data/needle_pick_sd \\
        --out-dir checkpoints/pick_sd/dynamics \\
        --epochs 30 --batch-size 32 --chunk-size 5
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder, NEEDLEPICK_SEG_MAP
from bsp_surgical.models.dynamics import InverseDynamics
from bsp_surgical.models.losses import inverse_dynamics_loss
from bsp_surgical.training.rgbd_dataset import RGBDSegDataset


def _device(req: str) -> torch.device:
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, nargs="+",
                        help="One or more training data dirs; episodes are unioned.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--num-seg-channels", type=int, default=8)
    parser.add_argument("--inverse-hidden", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="Fraction of episodes held out for validation (overfit check).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jaw-is-binary", action="store_true",
                        help="Treat jaw dim as binary classifier (BCE with pos_weight).")
    parser.add_argument("--jaw-pos-weight", type=float, default=10.0)
    parser.add_argument("--jaw-weight", type=float, default=1.0,
                        help="Weight of jaw BCE term when --jaw-is-binary.")
    parser.add_argument("--final-goal-prob", type=float, default=0.3,
                        help="Probability of sampling terminal state as goal in training (default 0.3).")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fixed-seg-map", choices=["none", "needlepick"],
                        default="none",
                        help="Use fixed body_id -> channel mapping (stable across scenes).")
    parser.add_argument("--use-proprio", action="store_true",
                        help="Concatenate proprioception to inverse input.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)
    print(f"device: {device}")

    dirs = args.data_dir if isinstance(args.data_dir, list) else [args.data_dir]
    seg_fixed_map = NEEDLEPICK_SEG_MAP if args.fixed_seg_map == "needlepick" else None
    dataset = RGBDSegDataset(dirs, chunk_size=args.chunk_size,
                             num_seg_channels=args.num_seg_channels,
                             final_goal_prob=args.final_goal_prob,
                             seg_fixed_map=seg_fixed_map,
                             use_proprio=args.use_proprio)
    proprio_dim = 0
    if args.use_proprio:
        # peek at the first trajectory to get proprio dim
        proprio_dim = int(dataset._trajs[0].proprioception.shape[-1])
        print(f"proprio_dim: {proprio_dim}")
    print(f"data dirs: {[str(d) for d in dirs]}")

    # Split by episode so val measures generalization to unseen rollouts,
    # not just unseen transitions within seen episodes.
    n_eps = len(dataset._trajs)
    n_val_eps = max(1, int(round(n_eps * args.val_frac)))
    val_ep_cutoff = n_eps - n_val_eps
    train_idx, val_idx = [], []
    for ep_i, start in enumerate(dataset._episode_starts):
        end = (dataset._episode_starts[ep_i + 1]
               if ep_i + 1 < n_eps else dataset._total)
        (train_idx if ep_i < val_ep_cutoff else val_idx).extend(range(start, end))
    from torch.utils.data import Subset
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    print(f"dataset: {len(dataset)} transitions ({len(train_set)} train / {len(val_set)} val "
          f"from {n_eps-n_val_eps}/{n_val_eps} episodes)")
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        pin_memory=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, drop_last=False,
                            pin_memory=True, persistent_workers=args.num_workers > 0)

    encoder = RGBDSegEncoder(
        num_seg_channels=args.num_seg_channels,
        resolution=128,
        feature_dim=args.feature_dim,
        dropout=args.dropout,
    ).to(device)
    inverse = InverseDynamics(
        latent_dim=args.feature_dim, action_dim=5,
        hidden=args.inverse_hidden, chunk_size=args.chunk_size,
        proprio_dim=proprio_dim,
        dropout=args.dropout,
    ).to(device)

    params = list(encoder.parameters()) + list(inverse.parameters())
    print(f"trainable params: {sum(p.numel() for p in params):,}")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    history = []
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        encoder.train()
        inverse.train()
        ep_loss = 0.0
        n = 0
        for batch in loader:
            batch = [x.to(device) for x in batch]
            if args.use_proprio:
                rgb, seg, depth, prop_t, a, rgb_n, seg_n, depth_n, prop_n = batch
            else:
                rgb, seg, depth, a, rgb_n, seg_n, depth_n = batch
                prop_t = None
            z_t = encoder(rgb, seg, depth)
            z_next = encoder(rgb_n, seg_n, depth_n)
            a_pred = inverse(z_t, z_next, prop_t) if args.use_proprio else inverse(z_t, z_next)
            loss = inverse_dynamics_loss(
                a_pred, a,
                jaw_weight=args.jaw_weight,
                jaw_is_binary=args.jaw_is_binary,
                jaw_pos_weight=args.jaw_pos_weight,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if math.isfinite(loss.item()):
                ep_loss += loss.item()
                n += 1
            step += 1
            if step % args.log_every == 0:
                print(f"step {step:>6d}  inv={loss.item():.4f}  ({step/(time.time()-t0):.1f} step/s)")

        # Val loss on held-out episodes
        encoder.eval(); inverse.eval()
        val_loss = 0.0; val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = [x.to(device) for x in batch]
                if args.use_proprio:
                    rgb, seg, depth, prop_t, a, rgb_n, seg_n, depth_n, prop_n = batch
                else:
                    rgb, seg, depth, a, rgb_n, seg_n, depth_n = batch
                    prop_t = None
                z_t = encoder(rgb, seg, depth)
                z_next = encoder(rgb_n, seg_n, depth_n)
                a_pred = inverse(z_t, z_next, prop_t) if args.use_proprio else inverse(z_t, z_next)
                vl = inverse_dynamics_loss(
                    a_pred, a,
                    jaw_weight=args.jaw_weight,
                    jaw_is_binary=args.jaw_is_binary,
                    jaw_pos_weight=args.jaw_pos_weight,
                )
                if math.isfinite(vl.item()):
                    val_loss += vl.item(); val_n += 1

        tr = ep_loss / max(n, 1)
        vl = val_loss / max(val_n, 1)
        gap = vl - tr
        history.append({"epoch": epoch, "inv": tr, "val": vl, "gap": gap})
        print(f"== epoch {epoch}: train={tr:.4f}  val={vl:.4f}  gap={gap:+.4f}")

        # Save after every epoch so a killed run still has a usable ckpt.
        torch.save({
            "encoder": encoder.state_dict(),
            "inverse": inverse.state_dict(),
            "feature_dim": args.feature_dim,
            "num_seg_channels": args.num_seg_channels,
            "chunk_size": args.chunk_size,
            "inverse_hidden": args.inverse_hidden,
            "dropout": args.dropout,
            "jaw_is_binary": args.jaw_is_binary,
            "jaw_pos_weight": args.jaw_pos_weight,
            "jaw_weight": args.jaw_weight,
            "proprio_dim": proprio_dim,
            "fixed_seg_map": args.fixed_seg_map,
            "epoch": epoch,
            "args": vars(args) | {"data_dir": [str(d) for d in dirs], "out_dir": str(args.out_dir)},
        }, args.out_dir / "rgbd_dynamics.pt")
        with open(args.out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    torch.save({
        "encoder": encoder.state_dict(),
        "inverse": inverse.state_dict(),
        "feature_dim": args.feature_dim,
        "num_seg_channels": args.num_seg_channels,
        "chunk_size": args.chunk_size,
        "inverse_hidden": args.inverse_hidden,
        "dropout": args.dropout,
        "jaw_is_binary": args.jaw_is_binary,
        "jaw_pos_weight": args.jaw_pos_weight,
        "jaw_weight": args.jaw_weight,
        "args": vars(args) | {"data_dir": [str(d) for d in dirs], "out_dir": str(args.out_dir)},
    }, args.out_dir / "rgbd_dynamics.pt")
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"saved in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""Train a conditional action-chunk diffusion policy on top of a
frozen RGBDSeg encoder. Replaces the MLP InverseDynamics.

Motivation: the MLP with smooth-L1 loss collapses multi-modal action
distributions to their mean ("garbage non-committal actions"). A
diffusion head models the full conditional distribution p(a | z_t,
z_goal) and samples from a single mode at inference.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from bsp_surgical.models.rgbd_encoder import RGBDSegEncoder
from bsp_surgical.models.action_diffusion import ActionDiffusion
from bsp_surgical.training.rgbd_dataset import RGBDSegDataset


def _device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    return torch.device(req)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, nargs="+")
    parser.add_argument("--encoder-ckpt", type=Path, required=True,
                        help="Path to rgbd_dynamics.pt (we load the frozen encoder).")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--num-timesteps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="If set, freeze encoder (uses pretrained features only). "
                             "Default: unfrozen — encoder trains end-to-end with the diffusion loss.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)
    print(f"device: {device}")

    # Load frozen encoder
    ckpt = torch.load(args.encoder_ckpt, map_location=device, weights_only=False)
    encoder = RGBDSegEncoder(
        num_seg_channels=ckpt["num_seg_channels"],
        resolution=128,
        feature_dim=ckpt["feature_dim"],
        dropout=ckpt.get("dropout", 0.0),
    ).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    if args.freeze_encoder:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad_(False)
        mode = "frozen"
    else:
        mode = "end-to-end (unfrozen)"
    feature_dim = ckpt["feature_dim"]
    num_seg = ckpt["num_seg_channels"]
    print(f"loaded encoder feature_dim={feature_dim}, num_seg={num_seg} ({mode})")

    dirs = args.data_dir if isinstance(args.data_dir, list) else [args.data_dir]
    dataset = RGBDSegDataset(dirs, chunk_size=args.chunk_size, num_seg_channels=num_seg)

    # Episode-level train/val split
    n_eps = len(dataset._trajs)
    n_val_eps = max(1, int(round(n_eps * args.val_frac)))
    cutoff = n_eps - n_val_eps
    train_idx, val_idx = [], []
    for ep_i, start in enumerate(dataset._episode_starts):
        end = dataset._episode_starts[ep_i + 1] if ep_i + 1 < n_eps else dataset._total
        (train_idx if ep_i < cutoff else val_idx).extend(range(start, end))
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    print(f"{len(train_set)} train / {len(val_set)} val transitions")
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, drop_last=False)

    diffusion = ActionDiffusion(
        latent_dim=feature_dim, chunk_size=args.chunk_size, action_dim=5,
        hidden=args.hidden, num_timesteps=args.num_timesteps,
    ).to(device)
    params = list(diffusion.parameters())
    if not args.freeze_encoder:
        params = params + list(encoder.parameters())
    print(f"trainable params: {sum(p.numel() for p in params):,} "
          f"(diffusion={sum(p.numel() for p in diffusion.parameters()):,})")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    history = []
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        diffusion.train()
        if not args.freeze_encoder:
            encoder.train()
        ep_loss, n = 0.0, 0
        for batch in loader:
            rgb, seg, depth, a, rgb_g, seg_g, depth_g = (x.to(device) for x in batch)
            if args.freeze_encoder:
                with torch.no_grad():
                    z_t = encoder(rgb, seg, depth)
                    z_goal = encoder(rgb_g, seg_g, depth_g)
            else:
                z_t = encoder(rgb, seg, depth)
                z_goal = encoder(rgb_g, seg_g, depth_g)
            loss = diffusion.training_loss(a, z_t, z_goal)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if math.isfinite(loss.item()):
                ep_loss += loss.item(); n += 1
            step += 1
            if step % args.log_every == 0:
                print(f"step {step:>6d}  loss={loss.item():.4f}  ({step/(time.time()-t0):.1f} step/s)")

        # Val
        diffusion.eval()
        encoder.eval()
        val_loss, val_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                rgb, seg, depth, a, rgb_g, seg_g, depth_g = (x.to(device) for x in batch)
                z_t = encoder(rgb, seg, depth)
                z_goal = encoder(rgb_g, seg_g, depth_g)
                vl = diffusion.training_loss(a, z_t, z_goal)
                if math.isfinite(vl.item()):
                    val_loss += vl.item(); val_n += 1

        tr = ep_loss / max(n, 1)
        vl = val_loss / max(val_n, 1)
        history.append({"epoch": epoch, "train": tr, "val": vl, "gap": vl - tr})
        print(f"== epoch {epoch}: train={tr:.4f}  val={vl:.4f}  gap={vl-tr:+.4f}")

        # Save per-epoch — include encoder if we're training it end-to-end
        save_dict = {
            "diffusion": diffusion.state_dict(),
            "feature_dim": feature_dim,
            "num_seg_channels": num_seg,
            "chunk_size": args.chunk_size,
            "action_dim": 5,
            "hidden": args.hidden,
            "num_timesteps": args.num_timesteps,
            "epoch": epoch,
            "freeze_encoder": args.freeze_encoder,
            "args": vars(args) | {"data_dir": [str(d) for d in dirs],
                                   "encoder_ckpt": str(args.encoder_ckpt),
                                   "out_dir": str(args.out_dir)},
        }
        if not args.freeze_encoder:
            # End-to-end trained encoder — save it so eval uses the right weights
            save_dict["encoder"] = encoder.state_dict()
            save_dict["encoder_dropout"] = ckpt.get("dropout", 0.0)
        torch.save(save_dict, args.out_dir / "action_diffusion.pt")
        with open(args.out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

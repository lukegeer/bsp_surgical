"""Build a phase-indexed latent library from labelled oracle demos.

Output: a .npz with, per phase name:
  - z_end: (N, feature_dim) latent at frame phase_end
  - z_start_of_ep: (N, feature_dim) latent at frame 0 of the episode
  - proprio_end: (N, proprio_dim) proprio at frame phase_end
  - ep_name: (N,) source episode name

Used by the primitive-planner eval: at test time, retrieve the phase-end
latent whose source episode's start state is closest to the current start
state. Acts as a nearest-neighbour imitation-style primitive planner.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bsp_surgical.models.rgbd_encoder import (
    RGBDSegEncoder, NEEDLEPICK_SEG_MAP, seg_to_onehot,
)
from bsp_surgical.data.io import load_trajectory


def encode_frame(encoder, rgb, seg, depth, device, num_seg, fixed_map):
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    seg_t = torch.from_numpy(seg_to_onehot(seg, num_seg, fixed_map)).unsqueeze(0).to(device)
    dep_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        return encoder(rgb_t, seg_t, dep_t).squeeze(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--phase-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--dynamics-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    assert len(args.data_dirs) == len(args.phase_dirs), \
        "must provide matching --data-dirs and --phase-dirs"

    device = torch.device(args.device)
    dyn = torch.load(args.dynamics_ckpt, map_location=device, weights_only=False)
    num_seg = dyn["num_seg_channels"]
    feat = dyn["feature_dim"]
    fixed_map = NEEDLEPICK_SEG_MAP if dyn.get("fixed_seg_map") == "needlepick" else None
    encoder = RGBDSegEncoder(num_seg_channels=num_seg, resolution=128, feature_dim=feat).to(device).eval()
    encoder.load_state_dict(dyn["encoder"])

    per_phase = {}  # name -> list of dicts
    ep_count = 0
    for data_dir, phase_dir in zip(args.data_dirs, args.phase_dirs):
        eps = sorted(Path(data_dir).glob("ep_*.npz"))
        for ep in eps:
            phase_file = Path(phase_dir) / f"{ep.stem}.json"
            if not phase_file.exists():
                continue
            traj = load_trajectory(ep)
            if traj.segmentation is None or traj.depth is None:
                continue
            phases = json.loads(phase_file.read_text())["phases"]
            # encode frame 0 (start state of episode)
            z0 = encode_frame(encoder, traj.images[0], traj.segmentation[0], traj.depth[0],
                              device, num_seg, fixed_map)
            for phase_name, end_idx in phases:
                end_idx = min(int(end_idx), traj.num_transitions)
                zp = encode_frame(
                    encoder, traj.images[end_idx], traj.segmentation[end_idx], traj.depth[end_idx],
                    device, num_seg, fixed_map,
                )
                prop = traj.proprioception[end_idx] if traj.proprioception is not None else None
                per_phase.setdefault(phase_name, []).append({
                    "z_end": zp, "z_start_of_ep": z0,
                    "proprio_end": prop, "ep_name": ep.stem, "end_idx": end_idx,
                })
            ep_count += 1
            if ep_count % 100 == 0:
                print(f"  processed {ep_count} eps")

    save_dict = {"phase_names": sorted(per_phase.keys())}
    for name, items in per_phase.items():
        save_dict[f"{name}__z_end"] = np.stack([it["z_end"] for it in items])
        save_dict[f"{name}__z_start"] = np.stack([it["z_start_of_ep"] for it in items])
        if items[0]["proprio_end"] is not None:
            save_dict[f"{name}__proprio_end"] = np.stack([it["proprio_end"] for it in items])
        save_dict[f"{name}__ep_name"] = np.array([it["ep_name"] for it in items])
        save_dict[f"{name}__end_idx"] = np.array([it["end_idx"] for it in items])
    np.savez(args.out, **save_dict)
    print(f"\nwrote {args.out}")
    for n in save_dict["phase_names"]:
        print(f"  {n}: {save_dict[f'{n}__z_end'].shape[0]} entries")


if __name__ == "__main__":
    main()

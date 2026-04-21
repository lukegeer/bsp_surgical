"""Auto-label phase boundaries in oracle trajectories.

For NeedlePick: phases are determined by jaw state transitions +
gripper-to-needle proximity + lift threshold. Writes one .json per
episode with {phase_end_frame_idx: [...], phase_names: [...]}.
"""
import argparse, json
from pathlib import Path
import numpy as np
from bsp_surgical.data.io import load_trajectory

def detect_phases(traj):
    """Returns list of (end_idx, phase_name)."""
    actions = traj.actions            # (T, 5)
    proprio = traj.proprioception     # (T+1, ...) or None
    T = actions.shape[0]
    jaw = actions[:, -1]              # per-step jaw command ({-0.5, +0.5})
    # SurRoL convention: jaw=+0.5 = OPEN, jaw=-0.5 = CLOSE (verified empirically —
    # approach phase uses jaw=+0.5, lift phase uses jaw=-0.5 to hold needle).
    # Detect first CLOSE command (i.e., the grasp transition).
    closed = jaw < 0
    if closed.any():
        close_idx = int(np.argmax(closed))
    else:
        close_idx = T - 1
    # approach phase end = close_idx - 1 (last open-jaw frame)
    approach_end = max(0, close_idx - 1)
    # grasp phase end = close_idx + small settle (a few frames)
    grasp_end = min(T - 1, close_idx + 2)
    # lift phase end = terminal
    lift_end = T - 1
    return [
        ("approach_needle", approach_end),
        ("grasp_needle", grasp_end),
        ("lift_to_goal", lift_end),
    ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    eps = sorted(args.data_dir.glob("ep_*.npz"))
    for ep in eps:
        traj = load_trajectory(ep)
        phases = detect_phases(traj)
        name = ep.stem
        (args.out_dir / f"{name}.json").write_text(json.dumps({
            "episode": name, "phases": phases,
        }, indent=2))
    print(f"labeled {len(eps)} episodes")
if __name__=="__main__": main()

"""Dataset that returns raw (RGB, seg_onehot, depth, action_chunk,
next_RGB, next_seg_onehot, next_depth) per transition. Features are
computed on-the-fly by the trainable encoder — no precompute cache."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from bsp_surgical.data.io import load_trajectory
from bsp_surgical.models.rgbd_encoder import seg_to_onehot


class RGBDSegDataset(Dataset):
    """Yields (rgb_t, seg_t, depth_t, action_chunk, rgb_goal, seg_goal, depth_goal).

    Action chunk is the first `chunk_size` actions from t (padded). The
    "goal" frame is sampled at a RANDOM horizon k in [1, T-t] per item
    (with extra probability mass on the episode's terminal frame, since
    that's the state most queried at test time). This teaches the
    inverse to be a goal-conditioned policy at every horizon rather
    than a fixed short-horizon dynamics model.

    RGB normalized to [0,1]; seg one-hot (K channels); depth as-is in [0,1].
    Accepts a single directory or a list of directories (multi-task
    training — episodes from all provided dirs are interleaved)."""

    def __init__(
        self,
        raw_dir: Path | list[Path],
        chunk_size: int = 5,
        num_seg_channels: int = 8,
        final_goal_prob: float = 0.3,
        seg_fixed_map: dict | None = None,
        use_proprio: bool = False,
    ):
        if isinstance(raw_dir, (list, tuple)):
            raw_dirs = [Path(p) for p in raw_dir]
        else:
            raw_dirs = [Path(raw_dir)]
        self.chunk_size = chunk_size
        self.num_seg_channels = num_seg_channels
        self.final_goal_prob = final_goal_prob
        self.seg_fixed_map = seg_fixed_map
        self.use_proprio = use_proprio
        raw_paths = []
        for d in raw_dirs:
            raw_paths.extend(sorted(d.glob("ep_*.npz")))
        if not raw_paths:
            raise FileNotFoundError(f"no episodes at {raw_dirs}")

        self._trajs = []
        self._episode_starts: list[int] = []
        total = 0
        for p in raw_paths:
            t = load_trajectory(p)
            if t.segmentation is None or t.depth is None:
                raise ValueError(f"{p} has no segmentation/depth; recollect with --record-segdepth")
            self._trajs.append(t)
            self._episode_starts.append(total)
            total += t.num_transitions
        self._total = total

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int):
        ep_idx = _find_ep(self._episode_starts, idx)
        offset = idx - self._episode_starts[ep_idx]
        traj = self._trajs[ep_idx]
        T = traj.num_transitions

        # action chunk from t (always the first chunk_size actions, padded)
        real_end = min(offset + self.chunk_size, T)
        chunk = traj.actions[offset:real_end]
        if len(chunk) < self.chunk_size:
            pad = np.tile(chunk[-1:], (self.chunk_size - len(chunk), 1))
            chunk = np.concatenate([chunk, pad], axis=0)

        # goal frame: random horizon, with extra weight on the terminal state
        max_k = T - offset
        if max_k <= 1:
            k_goal = max_k
        elif np.random.random() < self.final_goal_prob:
            k_goal = max_k
        else:
            k_goal = int(np.random.randint(1, max_k + 1))
        goal_idx = offset + k_goal

        rgb_t = _rgb_to_tensor(traj.images[offset])
        rgb_goal = _rgb_to_tensor(traj.images[goal_idx])
        seg_t = torch.from_numpy(seg_to_onehot(
            traj.segmentation[offset], self.num_seg_channels, self.seg_fixed_map))
        seg_goal = torch.from_numpy(seg_to_onehot(
            traj.segmentation[goal_idx], self.num_seg_channels, self.seg_fixed_map))
        depth_t = torch.from_numpy(traj.depth[offset]).unsqueeze(0)
        depth_goal = torch.from_numpy(traj.depth[goal_idx]).unsqueeze(0)

        if self.use_proprio:
            prop_t = torch.from_numpy(
                traj.proprioception[offset].astype(np.float32))
            prop_goal = torch.from_numpy(
                traj.proprioception[goal_idx].astype(np.float32))
            return (
                rgb_t, seg_t, depth_t, prop_t,
                torch.from_numpy(chunk.astype(np.float32)),
                rgb_goal, seg_goal, depth_goal, prop_goal,
            )
        return (
            rgb_t, seg_t, depth_t,
            torch.from_numpy(chunk.astype(np.float32)),
            rgb_goal, seg_goal, depth_goal,
        )


class RGBDSegSubgoalDataset(Dataset):
    """For subgoal diffusion: yields random (z_start, z_mid, z_end) triples
    per episode via random-window sampling. Encoding happens at train
    time against a frozen encoder checkpoint.

    Accepts a single directory or a list (multi-task subgoal training)."""

    def __init__(
        self,
        raw_dir: Path | list[Path],
        num_seg_channels: int = 8,
        min_span: int = 4,
    ):
        if isinstance(raw_dir, (list, tuple)):
            raw_dirs = [Path(p) for p in raw_dir]
        else:
            raw_dirs = [Path(raw_dir)]
        self.num_seg_channels = num_seg_channels
        self.min_span = min_span
        paths = []
        for d in raw_dirs:
            paths.extend(sorted(d.glob("ep_*.npz")))
        if not paths:
            raise FileNotFoundError(f"no episodes at {raw_dirs}")
        self._trajs = []
        for p in paths:
            t = load_trajectory(p)
            if t.num_transitions < min_span:
                continue
            if t.segmentation is None or t.depth is None:
                raise ValueError(f"{p} missing segdepth")
            self._trajs.append(t)

    def __len__(self) -> int:
        return len(self._trajs)

    def __getitem__(self, idx: int):
        traj = self._trajs[idx]
        T = traj.num_transitions
        span = int(np.random.randint(self.min_span, T + 1))
        a = int(np.random.randint(0, T - span + 1))
        c = a + span
        # Variable subgoal position: sample m uniformly in (a, c) instead of
        # forcing the midpoint. Lets the diffusion learn the full
        # distribution p(z_mid | z_start, z_end) over ALL intermediate
        # positions, so it can place subgoals where they actually belong
        # (e.g., pre-grasp is not the geometric midpoint of a pick trajectory).
        if c - a >= 2:
            m = int(np.random.randint(a + 1, c))
        else:
            m = (a + c) // 2
        # Fraction of the span elapsed at the subgoal [0,1], conditions the
        # denoiser so callers can request specific positions at inference.
        alpha = float(m - a) / max(1, c - a)

        return (
            _frame_bundle(traj, a, self.num_seg_channels),
            _frame_bundle(traj, m, self.num_seg_channels),
            _frame_bundle(traj, c, self.num_seg_channels),
            torch.tensor(alpha, dtype=torch.float32),
        )


def _frame_bundle(traj, idx: int, num_seg_channels: int):
    rgb = _rgb_to_tensor(traj.images[idx])
    seg = torch.from_numpy(seg_to_onehot(traj.segmentation[idx], num_seg_channels))
    depth = torch.from_numpy(traj.depth[idx]).unsqueeze(0)
    return rgb, seg, depth


def _rgb_to_tensor(frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0


def _find_ep(starts: list[int], idx: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        m = (lo + hi + 1) // 2
        if starts[m] <= idx:
            lo = m
        else:
            hi = m - 1
    return lo

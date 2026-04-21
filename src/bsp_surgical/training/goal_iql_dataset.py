"""Goal-conditioned transitions dataset with HER-style future relabeling.

State   : obs proprio (19-d for NeedlePick; 7-d for NeedleReach — padded).
Goal    : (target_xyz_rel 3, target_jaw 1) = 4-d. target_xyz_rel is
          expressed *relative* to the current ee position:
              goal = target_xyz_future - ee_xyz_current
          Relative goals eliminate the overshoot failure mode we saw
          with absolute targets — when goal ≈ 0, the ideal action is
          ≈ 0, and the MLP learns that trivially.
Action  : (dx, dy, dz, d_yaw, jaw) = 5-d, jaw ∈ {-0.5, +0.5}.
Reward  : sparse, +1 if ||achieved_{t+1} - target_xyz|| < eps AND
          jaw_command matches target_jaw, else 0.
Done    : reward > 0.

Achieved-goal slice: we use obs[7:10] which corresponds to needle xyz for
NeedlePick (and ee xyz for NeedleReach since it has no object) — safe as a
proxy because the oracle always aligns ee with the achieved slot.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from bsp_surgical.data.io import load_trajectory


def _achieved(proprio_row: np.ndarray) -> np.ndarray:
    """Extract achieved_goal proxy from an obs row.

    NeedlePick (19-d): obs[0:3] = ee_xyz, obs[7:10] = needle body center,
      obs[13:16] = needle tip (this matches env['achieved_goal']).
      We use obs[0:3] (ee_xyz) as the achieved slot because our subgoal
      layer will mostly want to position the *gripper*, not the needle.
    NeedleReach (7-d): obs[0:3] = ee_xyz.
    """
    return proprio_row[:3].astype(np.float32)


class GoalConditionedTransitions(Dataset):
    def __init__(
        self,
        data_dirs: Iterable[Path],
        obs_dim: int = 19,
        future_prob: float = 0.8,
        final_prob: float = 0.2,
        eps: float = 0.01,       # 1 cm success radius in ee-xyz
        gamma: float = 0.98,
        min_future_stride: int = 1,
        relative_goal: bool = True,
        # Noise augmentation: perturbs the ee xyz in the STATE only
        # (not the target) so the policy sees off-trajectory inputs
        # including states that are slightly past the goal. The action
        # target stays the oracle's command, which means the policy
        # learns to emit the "correct" command even from perturbed
        # states — including commands that reverse direction when the
        # perturbed state is past the goal.
        ee_noise_std: float = 0.0,
    ):
        self.relative_goal = relative_goal
        self.ee_noise_std = ee_noise_std
        assert abs(future_prob + final_prob - 1.0) < 1e-6, \
            "future_prob + final_prob must sum to 1"
        self.obs_dim = obs_dim
        self.future_prob = future_prob
        self.eps = eps
        self.gamma = gamma
        self.min_future_stride = min_future_stride
        self.episodes: list[dict] = []
        for d in data_dirs:
            for ep_path in sorted(Path(d).glob("ep_*.npz")):
                t = load_trajectory(ep_path)
                if t.proprioception is None:
                    continue
                prop = t.proprioception.astype(np.float32)
                if prop.shape[1] < obs_dim:
                    # pad (e.g., NeedleReach 7-d → 19-d by right-padding zeros)
                    pad = np.zeros((prop.shape[0], obs_dim - prop.shape[1]), dtype=np.float32)
                    prop = np.concatenate([prop, pad], axis=1)
                elif prop.shape[1] > obs_dim:
                    prop = prop[:, :obs_dim]
                actions = t.actions.astype(np.float32)
                self.episodes.append({
                    "prop": prop,                # (T+1, obs_dim)
                    "actions": actions,          # (T, 5)
                    "T": actions.shape[0],
                })
        # Pre-build global index of (ep_idx, t) transitions.
        self.index: list[tuple[int, int]] = []
        for i, e in enumerate(self.episodes):
            for t in range(e["T"]):
                self.index.append((i, t))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        ep_i, t = self.index[i]
        ep = self.episodes[ep_i]
        T = ep["T"]
        prop = ep["prop"]
        actions = ep["actions"]

        s_t = prop[t].copy()
        s_tp1 = prop[t + 1].copy()
        a_t = actions[t]
        if self.ee_noise_std > 0:
            noise = np.random.normal(0, self.ee_noise_std, 3).astype(np.float32)
            s_t[:3] = s_t[:3] + noise
            # leave s_tp1 unperturbed — it's used for V(s', g) target, and
            # shifting both would cancel out in the relative goal.

        # --- sample the goal ---
        if np.random.rand() < self.future_prob and t + self.min_future_stride < T:
            g_idx = int(np.random.randint(t + self.min_future_stride, T + 1))
        else:
            g_idx = T  # final state
        g_prop = prop[g_idx]
        g_xyz = _achieved(g_prop)                                  # (3,)
        # target_jaw = command *at* g_idx (i.e., the jaw the oracle commands
        # when it arrives at this state). For g_idx==T we use the last action.
        g_a_idx = min(g_idx, T - 1)
        g_jaw = np.float32(actions[g_a_idx, -1])
        if self.relative_goal:
            ee_now = _achieved(s_t)
            g_vec = (g_xyz - ee_now).astype(np.float32)
        else:
            g_vec = g_xyz.astype(np.float32)
        goal = np.concatenate([g_vec, [g_jaw]], axis=0).astype(np.float32)

        # --- reward / done ---
        achieved_next = _achieved(s_tp1)
        dist = float(np.linalg.norm(achieved_next - g_xyz))
        jaw_match = float(np.sign(a_t[-1]) == np.sign(g_jaw))
        done = (dist < self.eps) and bool(jaw_match)
        reward = 1.0 if done else 0.0

        return (
            torch.from_numpy(s_t),
            torch.from_numpy(goal),
            torch.from_numpy(a_t),
            torch.tensor(reward, dtype=torch.float32),
            torch.from_numpy(s_tp1),
            torch.tensor(1.0 if done else 0.0, dtype=torch.float32),
        )

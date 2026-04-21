"""Phase-filtered goal-conditioned dataset.

Same interface as `GoalConditionedTransitions` but restricted to
transitions belonging to ONE named phase (e.g. `approach_needle`).

Input: pairs of (data_dir, phase_dir). phase_dir contains per-episode
JSON files listing `phases: [[name, end_idx], ...]` (produced by
`scripts/label_phases.py`).

The goal sampling (HER-future) is restricted to frames *within the
same phase* as the current transition. That's what gives us a per-
primitive policy — the goal distribution is phase-specific, so the
advantage-weighted BC can't smear across primitive boundaries.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from bsp_surgical.data.io import load_trajectory


def _achieved(proprio_row: np.ndarray) -> np.ndarray:
    return proprio_row[:3].astype(np.float32)


def _phase_range(phases: list[tuple[str, int]], target: str) -> tuple[int, int] | None:
    """Return (start_idx, end_idx) inclusive for the target phase, or None."""
    prev = -1
    for name, end in phases:
        if name == target:
            return (prev + 1, int(end))
        prev = int(end)
    return None


class PhaseConditionedTransitions(Dataset):
    def __init__(
        self,
        data_dirs: Iterable[Path],
        phase_dirs: Iterable[Path],
        phase: str,
        obs_dim: int = 19,
        future_prob: float = 0.8,
        eps: float = 0.01,
        relative_goal: bool = True,
        ee_noise_std: float = 0.0,
    ):
        assert len(list(data_dirs)) == len(list(phase_dirs)), \
            "need matching data_dirs and phase_dirs"
        data_dirs = list(data_dirs)
        phase_dirs = list(phase_dirs)
        self.phase = phase
        self.obs_dim = obs_dim
        self.future_prob = future_prob
        self.eps = eps
        self.relative_goal = relative_goal
        self.ee_noise_std = ee_noise_std

        self.episodes: list[dict] = []
        for data_dir, phase_dir in zip(data_dirs, phase_dirs):
            for ep_path in sorted(Path(data_dir).glob("ep_*.npz")):
                phase_file = Path(phase_dir) / f"{ep_path.stem}.json"
                if not phase_file.exists():
                    continue
                phases = json.loads(phase_file.read_text())["phases"]
                rng = _phase_range(phases, phase)
                if rng is None:
                    continue
                lo, hi = rng
                if hi <= lo:          # empty phase
                    continue
                t = load_trajectory(ep_path)
                if t.proprioception is None:
                    continue
                prop = t.proprioception.astype(np.float32)
                if prop.shape[1] < obs_dim:
                    pad = np.zeros((prop.shape[0], obs_dim - prop.shape[1]),
                                   dtype=np.float32)
                    prop = np.concatenate([prop, pad], axis=1)
                elif prop.shape[1] > obs_dim:
                    prop = prop[:, :obs_dim]
                actions = t.actions.astype(np.float32)
                # Transitions in this phase are t in [lo, hi). (hi is
                # inclusive for the *state* but transition t = (s_t, a_t,
                # s_{t+1}) needs t <= hi-1 since hi is a frame index.)
                # Clamp to valid action range too.
                hi_t = min(hi, actions.shape[0])
                if hi_t <= lo:
                    continue
                self.episodes.append({
                    "prop": prop, "actions": actions,
                    "lo": lo, "hi_t": hi_t,
                })

        self.index: list[tuple[int, int]] = []
        for i, e in enumerate(self.episodes):
            for t in range(e["lo"], e["hi_t"]):
                self.index.append((i, t))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep_i, t = self.index[i]
        e = self.episodes[ep_i]
        prop = e["prop"]; actions = e["actions"]
        lo, hi_t = e["lo"], e["hi_t"]

        s_t   = prop[t].copy()
        s_tp1 = prop[t + 1].copy()
        a_t   = actions[t]
        if self.ee_noise_std > 0:
            s_t[:3] = s_t[:3] + np.random.normal(0, self.ee_noise_std, 3).astype(np.float32)

        # HER future goal — restricted to WITHIN this phase only.
        # Upper bound is hi_t (inclusive as a state index) but we sample
        # from [t+1, hi_t] so the goal is strictly in the future and
        # still within the phase.
        if np.random.rand() < self.future_prob and t + 1 < hi_t:
            g_idx = int(np.random.randint(t + 1, hi_t + 1))
        else:
            g_idx = hi_t      # phase-end state
        g_prop = prop[g_idx]
        g_xyz = _achieved(g_prop)
        g_a_idx = min(g_idx, actions.shape[0] - 1)
        g_jaw = np.float32(actions[g_a_idx, -1])
        if self.relative_goal:
            ee_now = _achieved(s_t)
            g_vec = (g_xyz - ee_now).astype(np.float32)
        else:
            g_vec = g_xyz.astype(np.float32)
        goal = np.concatenate([g_vec, [g_jaw]]).astype(np.float32)

        achieved_next = _achieved(s_tp1)
        dist = float(np.linalg.norm(achieved_next - g_xyz))
        jaw_match = float(np.sign(a_t[-1]) == np.sign(g_jaw))
        done = dist < self.eps and bool(jaw_match)
        reward = 1.0 if done else 0.0
        return (
            torch.from_numpy(s_t),
            torch.from_numpy(goal),
            torch.from_numpy(a_t),
            torch.tensor(reward, dtype=torch.float32),
            torch.from_numpy(s_tp1),
            torch.tensor(1.0 if done else 0.0, dtype=torch.float32),
        )

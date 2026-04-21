"""Learned subgoal generator: (proprio, phase_id) → (target_xyz, target_roll).

Replaces the hand-coded primitive library with a neural model trained on
oracle demonstrations. Input is privileged state (proprio, not vision) but
the subgoal is *generated* by the network, not computed by a formula.

Training data per oracle episode:
  for each phase in [approach_needle, descend_to_grasp, grasp_needle,
                    lift_to_goal]:
    input  = (proprio_at_episode_start, phase_id_onehot)
    output = (ee_xyz_at_phase_end, ee_roll_at_phase_end)

The `lift_to_goal` target is the needle's achieved_goal at phase end,
not the ee — caller decodes the output differently per phase.
"""
from __future__ import annotations
import torch
import torch.nn as nn


def _mlp(dims, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class SubgoalRegressor(nn.Module):
    def __init__(self, proprio_dim: int = 19, num_phases: int = 4,
                 hidden: int = 128, output_dim: int = 4,
                 dropout: float = 0.3):
        """output_dim = 4: (x, y, z, roll).

        Smaller hidden + heavy dropout — for approach/descend/grasp the
        target is a phase-only constant (proprio is irrelevant), and
        we don't want the net to overfit to spurious proprio features.
        """
        super().__init__()
        self.proprio_dim = proprio_dim
        self.num_phases = num_phases
        self.output_dim = output_dim
        self.net = _mlp([proprio_dim + num_phases, hidden, hidden, output_dim],
                         dropout=dropout)

    def forward(self, proprio: torch.Tensor, phase_id: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(
            phase_id.long(), num_classes=self.num_phases
        ).to(proprio.dtype)
        x = torch.cat([proprio, one_hot], dim=-1)
        return self.net(x)


PHASE_TO_ID = {
    "approach_needle":   0,
    "descend_to_grasp":  1,
    "grasp_needle":      2,
    "lift_to_goal":      3,
}

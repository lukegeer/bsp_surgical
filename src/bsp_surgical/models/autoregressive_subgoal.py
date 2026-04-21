"""Autoregressive subgoal regressor.

Given the current observation (proprio + achieved_goal + desired_goal), emit
the NEXT subgoal to pursue plus a 'done' flag. The caller runs the subgoal
via the primitive library and then re-queries — so the *sequence* of
subgoals emerges from the rollout, not from a hardcoded plan.

Output dims (7):
  0..2 : (dx, dy, dz)  residual from current achieved_goal
  3    : yaw_target    absolute world-frame yaw
  4    : jaw_target    -1 close, +1 open (logit-scaled to [-1,1])
  5    : done_logit    sigmoid → P(last subgoal)
  6    : feedback_logit sigmoid → P(use achieved_goal as the tracking signal,
                        i.e. object-in-hand). Falls out of the data — it's
                        true once the gripper has closed around an object.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class _ResidualBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = self.fc1(torch.nn.functional.gelu(self.norm1(x)))
        h = self.drop(h)
        h = self.fc2(torch.nn.functional.gelu(self.norm2(h)))
        h = self.drop(h)
        return x + h


class AutoregressiveSubgoal(nn.Module):
    """(obs, achieved, desired, step_k, prev_subgoal, task_id) → next subgoal + done.

    Now a deeper residual-MLP with configurable width/depth/dropout. Per-task
    output heads retained for memorization of task-specific end offsets.
    """

    def __init__(self, proprio_dim: int = 19, num_tasks: int = 3,
                 hidden: int = 256, dropout: float = 0.0, num_blocks: int = 2):
        super().__init__()
        self.num_tasks = num_tasks
        self.output_dim = 7
        self.num_blocks = num_blocks
        self.input_dim = proprio_dim + 3 + 3 + 1 + 5 + num_tasks
        self.proj = nn.Linear(self.input_dim, hidden)
        self.blocks = nn.ModuleList([_ResidualBlock(hidden, dropout)
                                      for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, self.output_dim)
                                      for _ in range(num_tasks)])

    def forward(self, proprio, achieved, desired, step_k, prev_subgoal, task_id):
        k = step_k.float().unsqueeze(-1) if step_k.dim() == 1 else step_k.float()
        task_oh = torch.nn.functional.one_hot(task_id.long(),
                                                num_classes=self.num_tasks).to(proprio.dtype)
        x = torch.cat([proprio, achieved, desired, k, prev_subgoal, task_oh], dim=-1)
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        all_heads = torch.stack([head(h) for head in self.heads], dim=1)
        idx = task_id.long().unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.output_dim)
        return all_heads.gather(1, idx).squeeze(1)

    @torch.no_grad()
    def predict(self, proprio, achieved, desired, step_k, prev_subgoal, task_id):
        out = self.forward(proprio, achieved, desired, step_k, prev_subgoal, task_id)
        return {
            "dxyz":     out[..., 0:3],
            "yaw":      out[..., 3],
            "jaw":      out[..., 4],
            "done_p":   torch.sigmoid(out[..., 5]),
            "feedback_p": torch.sigmoid(out[..., 6]),
        }

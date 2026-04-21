"""Bisection midpoint model.

Given two endpoint states and a task id, predict the midpoint state.
State is (x, y, z, yaw, jaw) — 5-d.

Used recursively:
  h(s0, s1)  = s_01
  h(s0, s_01) = s_001
  h(s_01, s1) = s_011
  ... etc.

Dropout is kept enabled at inference to generate Monte-Carlo uncertainty
estimates for tree-expansion priority.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class BisectionModel(nn.Module):
    def __init__(self, state_dim: int = 5, num_tasks: int = 5,
                 hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.state_dim = state_dim
        self.num_tasks = num_tasks
        # Inputs: left (5) + right (5) + desired_goal (3) + task_one_hot (num_tasks)
        self.input_dim = 2 * state_dim + 3 + num_tasks
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, state_dim) for _ in range(num_tasks)])

    def forward(self, left, right, desired, task_id):
        task_oh = torch.nn.functional.one_hot(task_id.long(), num_classes=self.num_tasks).to(left.dtype)
        x = torch.cat([left, right, desired, task_oh], dim=-1)
        h = self.net(x)
        all_heads = torch.stack([head(h) for head in self.heads], dim=1)
        idx = task_id.long().unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.state_dim)
        return all_heads.gather(1, idx).squeeze(1)

    @torch.no_grad()
    def predict_with_uncertainty(self, left, right, desired, task_id, n_samples: int = 16):
        """Enable dropout at inference, return (mean, std) over samples."""
        self.train()  # dropout on
        outputs = []
        for _ in range(n_samples):
            outputs.append(self.forward(left, right, desired, task_id))
        self.eval()
        out = torch.stack(outputs, dim=0)  # (N, B, state_dim)
        return out.mean(dim=0), out.std(dim=0)

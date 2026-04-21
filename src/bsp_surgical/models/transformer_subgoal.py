"""Transformer-based autoregressive subgoal regressor.

Drop-in replacement for the MLP autoregressive planner, using a small
encoder-only transformer over a sequence of token embeddings.

Tokens per forward pass:
  [obs_token]  [achieved_token]  [desired_token]  [step_k_token]
  [prev_subgoal_token]  [task_token]

Each scalar vector is linearly projected to d_model. A shared [CLS] token
is prepended; its final embedding feeds per-task output heads.

Size: 6 layers, d_model=256, 4 heads, ~5-10M params.
Same loss structure as the MLP version (xyz / yaw / jaw / done / feedback).
"""
from __future__ import annotations
import torch
import torch.nn as nn


class TokenEmb(nn.Module):
    """Linear projection of a variable-length vector into a single d_model token."""
    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        return self.proj(x)


class TransformerSubgoal(nn.Module):
    def __init__(self, proprio_dim: int = 32, num_tasks: int = 5,
                 d_model: int = 256, n_heads: int = 4, n_layers: int = 6,
                 dropout: float = 0.1):
        super().__init__()
        self.num_tasks = num_tasks
        self.d_model = d_model
        self.output_dim = 7  # (dxyz(3), yaw, jaw, done, feedback)

        # Token encoders
        self.obs_enc = TokenEmb(proprio_dim, d_model)
        self.ach_enc = TokenEmb(3, d_model)
        self.des_enc = TokenEmb(3, d_model)
        self.prev_enc = TokenEmb(5, d_model)
        self.step_enc = nn.Embedding(32, d_model)  # max 32 backward steps
        self.task_enc = nn.Embedding(num_tasks, d_model)

        # CLS token (learnable)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)

        # Positional embedding for the 7 token positions (cls + 6 content tokens)
        self.pos = nn.Parameter(torch.zeros(1, 7, d_model))
        nn.init.normal_(self.pos, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Per-task output heads (mirrors MLP version)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, self.output_dim))
            for _ in range(num_tasks)
        ])

    def forward(self, proprio, achieved, desired, step_k, prev_subgoal, task_id):
        B = proprio.shape[0]
        # Build token sequence: [cls, obs, ach, des, step, prev, task]
        obs_t   = self.obs_enc(proprio).unsqueeze(1)
        ach_t   = self.ach_enc(achieved).unsqueeze(1)
        des_t   = self.des_enc(desired).unsqueeze(1)
        prev_t  = self.prev_enc(prev_subgoal).unsqueeze(1)
        step_t  = self.step_enc(step_k.long().clamp(0, 31)).unsqueeze(1)
        task_t  = self.task_enc(task_id.long()).unsqueeze(1)
        cls_t   = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls_t, obs_t, ach_t, des_t, step_t, prev_t, task_t], dim=1)
        seq = seq + self.pos
        # Encode
        h = self.transformer(seq)
        # CLS embedding
        cls_out = h[:, 0]
        # Per-task head
        all_heads = torch.stack([head(cls_out) for head in self.heads], dim=1)  # B x T x O
        idx = task_id.long().unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.output_dim)
        return all_heads.gather(1, idx).squeeze(1)

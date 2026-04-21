"""Goal-conditioned Implicit Q-Learning (IQL) — Kostrikov et al. 2021.

Three networks over (state, goal, action):
  V(s, g)           value function, learned via expectile regression
  Q(s, g, a)        action-value, learned via TD with V as target
  pi(a | s, g)      policy, extracted via advantage-weighted regression

Two specialisations for our surgical pick task:
  - action head is split into continuous xyz+yaw (4-d) and a binary jaw
    classifier head. BCE on the jaw head avoids the mode-collapse we
    saw with joint L2 regression on bimodal targets.
  - AWR uses a Gaussian log-prob for xyz and log-sigmoid for jaw, so
    advantage-weighted BC works on both heads.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(dims: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ValueNet(nn.Module):
    def __init__(self, state_dim: int, goal_dim: int, hidden: int = 512, dropout: float = 0.0):
        super().__init__()
        self.net = _mlp([state_dim + goal_dim, hidden, hidden, 1], dropout)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, g], dim=-1)).squeeze(-1)


class TwinQNet(nn.Module):
    def __init__(self, state_dim: int, goal_dim: int, action_dim: int,
                 hidden: int = 512, dropout: float = 0.0):
        super().__init__()
        d_in = state_dim + goal_dim + action_dim
        self.q1 = _mlp([d_in, hidden, hidden, 1], dropout)
        self.q2 = _mlp([d_in, hidden, hidden, 1], dropout)

    def forward(self, s, g, a):
        x = torch.cat([s, g, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_min(self, s, g, a):
        q1, q2 = self.forward(s, g, a)
        return torch.minimum(q1, q2)


class SplitActionPolicy(nn.Module):
    """Gaussian head over (x, y, z, yaw) + Bernoulli over jaw.

    Action encoding assumed during train: a[:, :4] continuous in ~[-1, 1],
    a[:, 4] in {-0.5, +0.5}. At inference we sample xyz with reparam and
    threshold jaw logit at 0.
    """
    def __init__(self, state_dim: int, goal_dim: int, cont_dim: int = 4,
                 hidden: int = 512, dropout: float = 0.0,
                 log_std_min: float = -5.0, log_std_max: float = 2.0):
        super().__init__()
        self.cont_dim = cont_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.trunk = _mlp([state_dim + goal_dim, hidden, hidden], dropout)
        self.mu_head = nn.Linear(hidden, cont_dim)
        self.log_std_head = nn.Linear(hidden, cont_dim)
        self.jaw_head = nn.Linear(hidden, 1)

    def forward(self, s, g):
        h = self.trunk(torch.cat([s, g], dim=-1))
        mu = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        jaw_logit = self.jaw_head(h).squeeze(-1)
        return mu, log_std, jaw_logit

    @torch.no_grad()
    def act(self, s, g, deterministic: bool = True):
        mu, log_std, jaw_logit = self.forward(s, g)
        xyz = mu if deterministic else mu + torch.randn_like(mu) * log_std.exp()
        jaw = torch.where(jaw_logit > 0,
                          torch.full_like(jaw_logit, -0.5),   # close
                          torch.full_like(jaw_logit, 0.5))   # open
        # convention: policy outputs jaw=+0.5 for OPEN, -0.5 for CLOSE (SurRoL).
        # jaw_logit > 0 => predict close => -0.5
        return torch.cat([xyz, jaw.unsqueeze(-1)], dim=-1)

    def log_prob(self, s, g, a):
        """Log prob of recorded actions. Returns per-sample (sum over dims)."""
        mu, log_std, jaw_logit = self.forward(s, g)
        a_xyz = a[:, : self.cont_dim]
        a_jaw = a[:, self.cont_dim]
        # Gaussian log-prob for continuous part
        var = (2 * log_std).exp()
        log_p_xyz = (-0.5 * ((a_xyz - mu) ** 2) / var - log_std - 0.5 * torch.log(
            2 * torch.tensor(torch.pi, device=a.device))).sum(dim=-1)
        # jaw target: 1 if close (-0.5), 0 if open (+0.5)
        jaw_target = (a_jaw < 0).float()
        log_p_jaw = -F.binary_cross_entropy_with_logits(jaw_logit, jaw_target, reduction="none")
        return log_p_xyz + log_p_jaw


def expectile_loss(pred: torch.Tensor, target: torch.Tensor, tau: float) -> torch.Tensor:
    """L^tau_2 asymmetric loss used by IQL for the V-network."""
    diff = target - pred
    weight = torch.where(diff > 0, tau, 1.0 - tau)
    return (weight * diff.pow(2)).mean()

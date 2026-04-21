"""Conditional action-chunk diffusion policy (Diffusion Policy style).

Given (z_t, z_goal), samples an action chunk a_chunk ∈ R^{K x A} from
a learned conditional distribution p(a_chunk | z_t, z_goal), rather
than regressing the mean with smooth-L1.

Why: regression on multi-modal action distributions collapses to the
mean of modes (garbage non-committal actions). Diffusion preserves
multi-modality by modelling the full distribution and letting
inference sample from *one* mode.

Training: given (z_t, z_goal, a_chunk_true), noise a_chunk_true at
random timestep, predict the noise.

Inference: start from N(0, I), denoise via DDIM over 20 steps.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _ActionDenoiser(nn.Module):
    """ε-predicting MLP denoiser over flattened action chunk."""

    def __init__(
        self,
        latent_dim: int,
        chunk_size: int,
        action_dim: int,
        hidden: int = 512,
        time_dim: int = 128,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.flat_dim = chunk_size * action_dim

        self.time_embed = nn.Sequential(
            _SinusoidalTimeEmbed(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.ReLU(inplace=True),
            nn.Linear(time_dim, time_dim),
        )
        in_dim = self.flat_dim + 2 * latent_dim + time_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.flat_dim),
        )

    def forward(
        self,
        a_noised: torch.Tensor,  # (B, K, A)
        z_t: torch.Tensor,        # (B, latent_dim)
        z_goal: torch.Tensor,     # (B, latent_dim)
        t: torch.Tensor,          # (B,)
    ) -> torch.Tensor:
        B = a_noised.shape[0]
        t_emb = self.time_embed(t)
        a_flat = a_noised.reshape(B, self.flat_dim)
        x = torch.cat([a_flat, z_t, z_goal, t_emb], dim=-1)
        out = self.net(x)
        return out.reshape(B, self.chunk_size, self.action_dim)


class ActionDiffusion(nn.Module):
    """Wraps the action denoiser with a linear beta schedule + DDIM sampler.

    Replaces the MLP InverseDynamics. At inference, `sample(z_t, z_goal)`
    returns an action chunk drawn from the learned policy distribution
    — crucially, drawn from *a single mode* rather than averaged.
    """

    def __init__(
        self,
        latent_dim: int,
        chunk_size: int = 5,
        action_dim: int = 5,
        hidden: int = 512,
        num_timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.num_timesteps = num_timesteps
        self.denoiser = _ActionDenoiser(
            latent_dim, chunk_size, action_dim, hidden=hidden,
        )

        betas = torch.linspace(beta_start, beta_end, num_timesteps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))

    def add_noise(
        self, a_clean: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(a_clean)
        sqrt_ab = self.sqrt_alpha_bar[t].view(-1, 1, 1)
        sqrt_omb = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
        a_noisy = sqrt_ab * a_clean + sqrt_omb * noise
        return a_noisy, noise

    def training_loss(
        self,
        a_chunk_true: torch.Tensor,   # (B, K, A)
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        B = a_chunk_true.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=a_chunk_true.device)
        a_noisy, noise = self.add_noise(a_chunk_true, t)
        eps_pred = self.denoiser(a_noisy, z_t, z_goal, t)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def sample(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        num_inference_steps: int = 20,
    ) -> torch.Tensor:
        """DDIM sampling. Returns (B, K, A) action chunk."""
        B = z_t.shape[0]
        a = torch.randn(B, self.chunk_size, self.action_dim, device=z_t.device)
        step_ids = torch.linspace(
            self.num_timesteps - 1, 0, num_inference_steps, dtype=torch.long,
            device=z_t.device,
        )
        for i, t in enumerate(step_ids):
            t_batch = t.expand(B)
            eps_pred = self.denoiser(a, z_t, z_goal, t_batch)
            ab_t = self.alpha_bar[t]
            if i + 1 < len(step_ids):
                ab_prev = self.alpha_bar[step_ids[i + 1]]
            else:
                ab_prev = torch.tensor(1.0, device=a.device)
            a0_pred = (a - torch.sqrt(1 - ab_t) * eps_pred) / torch.sqrt(ab_t)
            a = torch.sqrt(ab_prev) * a0_pred + torch.sqrt(1 - ab_prev) * eps_pred
        return a

    @torch.no_grad()
    def sample_with_rerank(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        anchor_actions: torch.Tensor,  # (N, K, A) training action chunks
        num_candidates: int = 8,
        num_inference_steps: int = 20,
    ) -> torch.Tensor:
        """Compositional rerank: sample K candidates, pick the one closest
        to any anchor action chunk. Nudges the policy toward training-
        distribution action sequences at test time on unseen tasks.
        """
        B = z_t.shape[0]
        assert B == 1, "rerank expects batch=1 (single query)"
        z_t_b = z_t.expand(num_candidates, -1)
        z_goal_b = z_goal.expand(num_candidates, -1)
        cands = self.sample(z_t_b, z_goal_b, num_inference_steps=num_inference_steps)
        # Flat cosine similarity between candidate (flattened chunk) and each anchor
        cands_flat = cands.reshape(num_candidates, -1)
        anchors_flat = anchor_actions.reshape(anchor_actions.shape[0], -1)
        cands_n = F.normalize(cands_flat, dim=-1)
        anchors_n = F.normalize(anchors_flat, dim=-1)
        sim = cands_n @ anchors_n.T
        best_scores, _ = sim.max(dim=1)
        return cands[best_scores.argmax()].unsqueeze(0)

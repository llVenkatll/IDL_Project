"""
Noise schedules for diffusion models.
Provides beta schedules and precomputed diffusion parameters.
"""

import torch
import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass


def linear_beta_schedule(
    num_timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """
    Linear beta schedule from DDPM paper.

    Args:
        num_timesteps: Number of diffusion timesteps
        beta_start: Starting beta value
        beta_end: Ending beta value

    Returns:
        Beta values for each timestep (T,)
    """
    return torch.linspace(beta_start, beta_end, num_timesteps)


def cosine_beta_schedule(
    num_timesteps: int,
    s: float = 0.008,
    max_beta: float = 0.999,
) -> torch.Tensor:
    """
    Cosine beta schedule from "Improved Denoising Diffusion Probabilistic Models".

    Better for image generation as it has less noise destruction in early timesteps.

    Args:
        num_timesteps: Number of diffusion timesteps
        s: Small offset to prevent singularity at t=0
        max_beta: Maximum beta value to prevent instability

    Returns:
        Beta values for each timestep (T,)
    """
    steps = num_timesteps + 1
    t = torch.linspace(0, num_timesteps, steps)

    # Cumulative alpha schedule using cosine
    f_t = torch.cos(((t / num_timesteps) + s) / (1 + s) * (np.pi / 2)) ** 2
    alpha_bar = f_t / f_t[0]

    # Compute betas from alpha_bar
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    betas = torch.clamp(betas, 0.0, max_beta)

    return betas


def get_beta_schedule(
    schedule_type: str,
    num_timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """
    Get beta schedule by name.

    Args:
        schedule_type: "linear" or "cosine"
        num_timesteps: Number of timesteps
        beta_start: Start beta for linear schedule
        beta_end: End beta for linear schedule

    Returns:
        Beta values tensor (T,)
    """
    if schedule_type == "linear":
        return linear_beta_schedule(num_timesteps, beta_start, beta_end)
    elif schedule_type == "cosine":
        return cosine_beta_schedule(num_timesteps)
    else:
        raise ValueError(f"Unknown beta schedule: {schedule_type}")


@dataclass
class DiffusionParams:
    """Container for precomputed diffusion parameters."""

    betas: torch.Tensor  # (T,)
    alphas: torch.Tensor  # (T,)
    alpha_bars: torch.Tensor  # (T,) cumulative product of alphas
    alpha_bars_prev: torch.Tensor  # (T,) alpha_bars shifted by 1

    # For q(x_t | x_0) - forward process
    sqrt_alpha_bars: torch.Tensor  # (T,)
    sqrt_one_minus_alpha_bars: torch.Tensor  # (T,)

    # For p(x_{t-1} | x_t) - reverse process
    sqrt_recip_alphas: torch.Tensor  # (T,)
    sqrt_recip_alpha_bars: torch.Tensor  # (T,)
    sqrt_recipm1_alpha_bars: torch.Tensor  # (T,) sqrt(1/alpha_bar - 1)

    # Posterior mean coefficients
    posterior_mean_coef1: torch.Tensor  # (T,)
    posterior_mean_coef2: torch.Tensor  # (T,)

    # Posterior variance
    posterior_variance: torch.Tensor  # (T,)
    posterior_log_variance_clipped: torch.Tensor  # (T,)

    num_timesteps: int

    def to(self, device: torch.device) -> "DiffusionParams":
        """Move all tensors to device."""
        return DiffusionParams(
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alpha_bars=self.alpha_bars.to(device),
            alpha_bars_prev=self.alpha_bars_prev.to(device),
            sqrt_alpha_bars=self.sqrt_alpha_bars.to(device),
            sqrt_one_minus_alpha_bars=self.sqrt_one_minus_alpha_bars.to(device),
            sqrt_recip_alphas=self.sqrt_recip_alphas.to(device),
            sqrt_recip_alpha_bars=self.sqrt_recip_alpha_bars.to(device),
            sqrt_recipm1_alpha_bars=self.sqrt_recipm1_alpha_bars.to(device),
            posterior_mean_coef1=self.posterior_mean_coef1.to(device),
            posterior_mean_coef2=self.posterior_mean_coef2.to(device),
            posterior_variance=self.posterior_variance.to(device),
            posterior_log_variance_clipped=self.posterior_log_variance_clipped.to(device),
            num_timesteps=self.num_timesteps,
        )


def get_diffusion_params(
    schedule_type: str = "cosine",
    num_timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> DiffusionParams:
    """
    Compute all diffusion parameters from beta schedule.

    Args:
        schedule_type: Type of beta schedule
        num_timesteps: Number of timesteps
        beta_start: Start beta for linear schedule
        beta_end: End beta for linear schedule

    Returns:
        DiffusionParams containing all precomputed values
    """
    betas = get_beta_schedule(schedule_type, num_timesteps, beta_start, beta_end)
    alphas = 1.0 - betas

    # Cumulative product of alphas
    alpha_bars = torch.cumprod(alphas, dim=0)
    alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])

    # Forward process coefficients
    sqrt_alpha_bars = torch.sqrt(alpha_bars)
    sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars)

    # Reverse process coefficients
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_recip_alpha_bars = torch.sqrt(1.0 / alpha_bars)
    sqrt_recipm1_alpha_bars = torch.sqrt(1.0 / alpha_bars - 1)

    # Posterior q(x_{t-1} | x_t, x_0) coefficients
    # Mean: coef1 * x_0 + coef2 * x_t
    posterior_mean_coef1 = betas * torch.sqrt(alpha_bars_prev) / (1.0 - alpha_bars)
    posterior_mean_coef2 = (1.0 - alpha_bars_prev) * torch.sqrt(alphas) / (1.0 - alpha_bars)

    # Posterior variance
    posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)

    # Clipped log variance for numerical stability
    posterior_log_variance_clipped = torch.log(
        torch.clamp(posterior_variance, min=1e-20)
    )

    return DiffusionParams(
        betas=betas,
        alphas=alphas,
        alpha_bars=alpha_bars,
        alpha_bars_prev=alpha_bars_prev,
        sqrt_alpha_bars=sqrt_alpha_bars,
        sqrt_one_minus_alpha_bars=sqrt_one_minus_alpha_bars,
        sqrt_recip_alphas=sqrt_recip_alphas,
        sqrt_recip_alpha_bars=sqrt_recip_alpha_bars,
        sqrt_recipm1_alpha_bars=sqrt_recipm1_alpha_bars,
        posterior_mean_coef1=posterior_mean_coef1,
        posterior_mean_coef2=posterior_mean_coef2,
        posterior_variance=posterior_variance,
        posterior_log_variance_clipped=posterior_log_variance_clipped,
        num_timesteps=num_timesteps,
    )


def extract(tensor: torch.Tensor, t: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
    """
    Extract values from tensor at timestep t and reshape for broadcasting.

    Args:
        tensor: Parameter tensor (T,)
        t: Timestep indices (B,)
        shape: Target shape for broadcasting (B, C, H, W)

    Returns:
        Extracted values reshaped to (B, 1, 1, 1)
    """
    batch_size = t.shape[0]
    out = tensor.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(shape) - 1)))

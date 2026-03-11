"""
Samplers for diffusion models.
Includes standard DDPM sampling and accelerated DDIM sampling.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, Union, List
from tqdm import tqdm

from ..diffusion.noise_schedule import extract, get_diffusion_params


class DDPMSampler:
    """
    Standard DDPM sampler using full reverse process.

    Uses all T timesteps for sampling.
    """

    def __init__(
        self,
        model: nn.Module,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        device: Union[str, torch.device] = "cuda",
    ):
        """
        Args:
            model: Denoising model (predicts noise)
            num_timesteps: Number of diffusion timesteps
            beta_schedule: Type of beta schedule
            device: Device to run on
        """
        self.model = model
        self.num_timesteps = num_timesteps
        self.device = torch.device(device)

        # Get diffusion parameters
        self.params = get_diffusion_params(
            schedule_type=beta_schedule,
            num_timesteps=num_timesteps,
        ).to(self.device)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        image_size: int = 256,
        channels: int = 1,
        kspace: Optional[torch.Tensor] = None,
        progress_bar: bool = True,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        Generate samples using DDPM reverse process.

        Args:
            batch_size: Number of samples to generate
            image_size: Size of output images
            channels: Number of image channels
            kspace: Optional k-space conditioning
            progress_bar: Whether to show progress bar
            clip_denoised: Whether to clip denoised predictions

        Returns:
            Generated samples (B, C, H, W)
        """
        self.model.eval()
        shape = (batch_size, channels, image_size, image_size)

        # Start from noise
        x = torch.randn(shape, device=self.device)

        timesteps = reversed(range(self.num_timesteps))
        if progress_bar:
            timesteps = tqdm(timesteps, desc="DDPM Sampling", total=self.num_timesteps)

        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            x = self._p_sample(x, t_batch, kspace, clip_denoised)

        return x

    def _p_sample(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        kspace: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """Single reverse diffusion step."""
        # Predict noise
        noise_pred = self.model(x_t, t, kspace=kspace)

        # Predict x_0
        sqrt_recip_alpha_bar = extract(self.params.sqrt_recip_alpha_bars, t, x_t.shape)
        sqrt_recipm1_alpha_bar = extract(self.params.sqrt_recipm1_alpha_bars, t, x_t.shape)
        x_0_pred = sqrt_recip_alpha_bar * x_t - sqrt_recipm1_alpha_bar * noise_pred

        if clip_denoised:
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        # Compute posterior mean
        coef1 = extract(self.params.posterior_mean_coef1, t, x_t.shape)
        coef2 = extract(self.params.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * x_0_pred + coef2 * x_t

        # Compute posterior variance
        log_var = extract(self.params.posterior_log_variance_clipped, t, x_t.shape)

        # Sample (no noise at t=0)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x_t.dim() - 1)))

        return mean + nonzero_mask * torch.exp(0.5 * log_var) * noise


class DDIMSampler:
    """
    DDIM sampler for accelerated sampling.

    Can use fewer steps than training (e.g., 50-100 instead of 1000).
    """

    def __init__(
        self,
        model: nn.Module,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        device: Union[str, torch.device] = "cuda",
    ):
        """
        Args:
            model: Denoising model
            num_timesteps: Original number of training timesteps
            beta_schedule: Type of beta schedule
            device: Device to run on
        """
        self.model = model
        self.num_timesteps = num_timesteps
        self.device = torch.device(device)

        # Get diffusion parameters
        self.params = get_diffusion_params(
            schedule_type=beta_schedule,
            num_timesteps=num_timesteps,
        ).to(self.device)

    def _get_ddim_timesteps(self, ddim_steps: int) -> np.ndarray:
        """Get uniformly spaced timesteps for DDIM."""
        # Use uniform spacing
        c = self.num_timesteps // ddim_steps
        timesteps = np.asarray(list(range(0, self.num_timesteps, c))) + 1
        return timesteps

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        image_size: int = 256,
        channels: int = 1,
        ddim_steps: int = 50,
        eta: float = 0.0,
        kspace: Optional[torch.Tensor] = None,
        progress_bar: bool = True,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        Generate samples using DDIM.

        Args:
            batch_size: Number of samples to generate
            image_size: Size of output images
            channels: Number of image channels
            ddim_steps: Number of DDIM steps (can be < num_timesteps)
            eta: DDIM eta parameter (0 = deterministic, 1 = DDPM)
            kspace: Optional k-space conditioning
            progress_bar: Whether to show progress bar
            clip_denoised: Whether to clip denoised predictions

        Returns:
            Generated samples (B, C, H, W)
        """
        self.model.eval()
        shape = (batch_size, channels, image_size, image_size)

        # Get DDIM timesteps
        timesteps = self._get_ddim_timesteps(ddim_steps)

        # Start from noise
        x = torch.randn(shape, device=self.device)

        # Reverse iteration
        iterator = reversed(list(enumerate(timesteps)))
        if progress_bar:
            iterator = tqdm(iterator, desc="DDIM Sampling", total=len(timesteps))

        for i, t in iterator:
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

            # Get prev timestep
            t_prev = timesteps[i - 1] if i > 0 else 0
            t_prev_batch = torch.full((batch_size,), t_prev, device=self.device, dtype=torch.long)

            x = self._ddim_step(x, t_batch, t_prev_batch, eta, kspace, clip_denoised)

        return x

    def _ddim_step(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        eta: float,
        kspace: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """Single DDIM step from t to t_prev."""
        # Get alpha values
        alpha_bar_t = extract(self.params.alpha_bars, t, x_t.shape)
        alpha_bar_t_prev = extract(self.params.alpha_bars, t_prev, x_t.shape)

        # Handle t_prev = 0 case
        alpha_bar_t_prev = torch.where(
            t_prev[:, None, None, None] == 0,
            torch.ones_like(alpha_bar_t_prev),
            alpha_bar_t_prev,
        )

        # Predict noise
        noise_pred = self.model(x_t, t, kspace=kspace)

        # Predict x_0
        sqrt_alpha_bar = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar_t)
        x_0_pred = (x_t - sqrt_one_minus_alpha_bar * noise_pred) / sqrt_alpha_bar

        if clip_denoised:
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        # DDIM update
        sqrt_alpha_bar_prev = torch.sqrt(alpha_bar_t_prev)
        sqrt_one_minus_alpha_bar_prev = torch.sqrt(1 - alpha_bar_t_prev)

        # Compute sigma
        sigma = eta * torch.sqrt(
            (1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_t_prev)
        )

        # Direction pointing to x_t
        direction = sqrt_one_minus_alpha_bar_prev * noise_pred

        # Subtract sigma term if eta > 0
        if eta > 0:
            direction = torch.sqrt(1 - alpha_bar_t_prev - sigma**2) * noise_pred

        # Compute x_{t-1}
        x_prev = sqrt_alpha_bar_prev * x_0_pred + direction

        # Add noise if eta > 0
        if eta > 0:
            noise = torch.randn_like(x_t)
            nonzero_mask = (t_prev != 0).float().view(-1, *([1] * (x_t.dim() - 1)))
            x_prev = x_prev + nonzero_mask * sigma * noise

        return x_prev


def create_sampler(
    model: nn.Module,
    sampler_type: str = "ddpm",
    num_timesteps: int = 1000,
    beta_schedule: str = "cosine",
    device: Union[str, torch.device] = "cuda",
) -> Union[DDPMSampler, DDIMSampler]:
    """
    Factory function to create a sampler.

    Args:
        model: Denoising model
        sampler_type: "ddpm" or "ddim"
        num_timesteps: Number of training timesteps
        beta_schedule: Beta schedule type
        device: Device to run on

    Returns:
        Sampler instance
    """
    if sampler_type.lower() == "ddpm":
        return DDPMSampler(model, num_timesteps, beta_schedule, device)
    elif sampler_type.lower() == "ddim":
        return DDIMSampler(model, num_timesteps, beta_schedule, device)
    else:
        raise ValueError(f"Unknown sampler type: {sampler_type}")

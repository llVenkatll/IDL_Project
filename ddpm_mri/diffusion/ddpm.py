"""
Denoising Diffusion Probabilistic Model (DDPM) implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, Union
from tqdm import tqdm

from .noise_schedule import get_diffusion_params, extract, DiffusionParams
from ..data.kspace_utils import image_to_kspace, complex_to_2ch


class DDPM(nn.Module):
    """
    DDPM: Denoising Diffusion Probabilistic Model.

    Implements the forward (noising) and reverse (denoising) diffusion processes.
    """

    def __init__(
        self,
        model: nn.Module,
        num_timesteps: int = 1000,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        noise_loss_weight: float = 1.0,
        kspace_consistency_weight: float = 0.1,
        device: Union[str, torch.device] = "cuda",
    ):
        """
        Args:
            model: U-Net model for noise prediction
            num_timesteps: Number of diffusion steps
            beta_schedule: Type of beta schedule ("linear" or "cosine")
            beta_start: Starting beta for linear schedule
            beta_end: Ending beta for linear schedule
            noise_loss_weight: Weight for noise prediction loss
            kspace_consistency_weight: Weight for k-space consistency loss
            device: Device to run on
        """
        super().__init__()

        self.model = model
        self.num_timesteps = num_timesteps
        self.noise_loss_weight = noise_loss_weight
        self.kspace_consistency_weight = kspace_consistency_weight
        self.device = device

        # Get diffusion parameters
        self.params = get_diffusion_params(
            schedule_type=beta_schedule,
            num_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
        )

    def to(self, device: torch.device) -> "DDPM":
        """Move model and parameters to device."""
        super().to(device)
        self.device = device
        self.params = self.params.to(device)
        return self

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process: q(x_t | x_0).

        Sample x_t from x_0 and noise at timestep t.

        Args:
            x_0: Clean images (B, C, H, W)
            t: Timesteps (B,)
            noise: Optional pre-sampled noise (B, C, H, W)

        Returns:
            Tuple of (x_t, noise)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_bar = extract(self.params.sqrt_alpha_bars, t, x_0.shape)
        sqrt_one_minus_alpha_bar = extract(self.params.sqrt_one_minus_alpha_bars, t, x_0.shape)

        # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

        return x_t, noise

    def predict_x0_from_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict x_0 from x_t and predicted noise.

        x_0 = (x_t - sqrt(1 - alpha_bar) * noise) / sqrt(alpha_bar)

        Args:
            x_t: Noisy images (B, C, H, W)
            t: Timesteps (B,)
            noise: Predicted noise (B, C, H, W)

        Returns:
            Predicted x_0 (B, C, H, W)
        """
        sqrt_recip_alpha_bar = extract(self.params.sqrt_recip_alpha_bars, t, x_t.shape)
        sqrt_recipm1_alpha_bar = extract(self.params.sqrt_recipm1_alpha_bars, t, x_t.shape)

        x_0 = sqrt_recip_alpha_bar * x_t - sqrt_recipm1_alpha_bar * noise

        return x_0

    def q_posterior_mean_variance(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute posterior q(x_{t-1} | x_t, x_0) mean and variance.

        Args:
            x_0: Clean images (B, C, H, W)
            x_t: Noisy images (B, C, H, W)
            t: Timesteps (B,)

        Returns:
            Tuple of (mean, variance, log_variance)
        """
        coef1 = extract(self.params.posterior_mean_coef1, t, x_t.shape)
        coef2 = extract(self.params.posterior_mean_coef2, t, x_t.shape)

        posterior_mean = coef1 * x_0 + coef2 * x_t

        posterior_variance = extract(self.params.posterior_variance, t, x_t.shape)
        posterior_log_variance = extract(self.params.posterior_log_variance_clipped, t, x_t.shape)

        return posterior_mean, posterior_variance, posterior_log_variance

    def p_mean_variance(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        kspace: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute p(x_{t-1} | x_t) mean and variance using the model.

        Args:
            x_t: Noisy images (B, C, H, W)
            t: Timesteps (B,)
            kspace: Optional k-space input for dual-domain model
            clip_denoised: Whether to clip predicted x_0 to [-1, 1]

        Returns:
            Dict containing mean, variance, log_variance, and predicted x_0
        """
        # Predict noise
        noise_pred = self.model(x_t, t, kspace=kspace)

        # Predict x_0
        x_0_pred = self.predict_x0_from_noise(x_t, t, noise_pred)

        if clip_denoised:
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        # Get posterior
        mean, variance, log_variance = self.q_posterior_mean_variance(x_0_pred, x_t, t)

        return {
            "mean": mean,
            "variance": variance,
            "log_variance": log_variance,
            "x_0_pred": x_0_pred,
            "noise_pred": noise_pred,
        }

    @torch.no_grad()
    def p_sample(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        kspace: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        Sample x_{t-1} from p(x_{t-1} | x_t).

        Single step of the reverse diffusion process.

        Args:
            x_t: Noisy images (B, C, H, W)
            t: Timesteps (B,)
            kspace: Optional k-space input
            clip_denoised: Whether to clip denoised prediction

        Returns:
            Sampled x_{t-1} (B, C, H, W)
        """
        out = self.p_mean_variance(x_t, t, kspace, clip_denoised)

        # No noise at t=0
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x_t.dim() - 1)))

        # Sample: mean + sqrt(variance) * noise
        sample = out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise

        return sample

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        image_size: int = 256,
        channels: int = 1,
        kspace: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
        progress_bar: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, list]]:
        """
        Generate samples using the full reverse diffusion process.

        Args:
            batch_size: Number of samples to generate
            image_size: Size of output images
            channels: Number of image channels
            kspace: Optional k-space conditioning
            return_intermediates: Whether to return intermediate samples
            progress_bar: Whether to show progress bar

        Returns:
            Generated samples (B, C, H, W), optionally with intermediates
        """
        device = self.device
        shape = (batch_size, channels, image_size, image_size)

        # Start from pure noise
        x = torch.randn(shape, device=device)

        intermediates = []
        timesteps = reversed(range(self.num_timesteps))

        if progress_bar:
            timesteps = tqdm(timesteps, desc="Sampling", total=self.num_timesteps)

        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, t_batch, kspace, clip_denoised=True)

            if return_intermediates and t % 100 == 0:
                intermediates.append(x.clone())

        if return_intermediates:
            return x, intermediates
        return x

    def loss(
        self,
        x_0: torch.Tensor,
        kspace: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.

        Args:
            x_0: Clean images (B, C, H, W)
            kspace: K-space data (B, 2, H, W)
            noise: Optional pre-sampled noise
            t: Optional pre-sampled timesteps

        Returns:
            Dict containing total loss and component losses
        """
        batch_size = x_0.shape[0]
        device = x_0.device

        # Sample random timesteps
        if t is None:
            t = torch.randint(0, self.num_timesteps, (batch_size,), device=device)

        # Sample noise
        if noise is None:
            noise = torch.randn_like(x_0)

        # Forward diffusion
        x_t, noise = self.q_sample(x_0, t, noise)

        # Predict noise
        noise_pred = self.model(x_t, t, kspace=kspace)

        # Noise prediction loss (MSE)
        noise_loss = F.mse_loss(noise_pred, noise)

        # K-space consistency loss (optional, only on CUDA - MPS doesn't support complex FFT)
        kspace_loss = torch.tensor(0.0, device=device)
        if self.kspace_consistency_weight > 0 and kspace is not None and device.type == "cuda":
            # Predict x_0 and compute its k-space
            x_0_pred = self.predict_x0_from_noise(x_t, t, noise_pred)
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

            # Convert to k-space
            kspace_pred = image_to_kspace(x_0_pred)
            kspace_pred_2ch = complex_to_2ch(kspace_pred)

            # Normalize for comparison (both should be in [-1, 1])
            kspace_loss = F.mse_loss(kspace_pred_2ch, kspace)

        # Total loss
        total_loss = (
            self.noise_loss_weight * noise_loss
            + self.kspace_consistency_weight * kspace_loss
        )

        return {
            "loss": total_loss,
            "noise_loss": noise_loss,
            "kspace_loss": kspace_loss,
        }

    def forward(
        self,
        x_0: torch.Tensor,
        kspace: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass (computes loss).

        Args:
            x_0: Clean images (B, C, H, W)
            kspace: K-space data (B, 2, H, W)

        Returns:
            Loss dictionary
        """
        return self.loss(x_0, kspace)

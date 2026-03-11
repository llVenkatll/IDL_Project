"""
Time and positional embeddings for diffusion models.
"""

import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal positional embeddings for timesteps.

    Based on the transformer positional encoding but adapted for scalar timesteps.
    Maps timestep t to a vector of size embed_dim.
    """

    def __init__(self, embed_dim: int, max_period: int = 10000):
        """
        Args:
            embed_dim: Dimension of the embedding
            max_period: Controls the minimum frequency of the embeddings
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal embeddings.

        Args:
            timesteps: Tensor of shape (batch_size,) containing timestep indices

        Returns:
            Embeddings of shape (batch_size, embed_dim)
        """
        half_dim = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
            / half_dim
        )

        # (batch_size, 1) * (half_dim,) -> (batch_size, half_dim)
        args = timesteps[:, None].float() * freqs[None, :]

        # Concatenate sin and cos
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        # Handle odd embed_dim
        if self.embed_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)

        return embedding


class TimeEmbedding(nn.Module):
    """
    Complete time embedding module with MLP projection.

    Applies sinusoidal embedding followed by two linear layers with activation.
    """

    def __init__(self, time_channels: int, embed_dim: int):
        """
        Args:
            time_channels: Number of channels for sinusoidal embedding (typically same as base_channels)
            embed_dim: Final embedding dimension (typically 4 * base_channels)
        """
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(time_channels)
        self.mlp = nn.Sequential(
            nn.Linear(time_channels, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Compute time embeddings.

        Args:
            timesteps: Tensor of shape (batch_size,)

        Returns:
            Embeddings of shape (batch_size, embed_dim)
        """
        x = self.sinusoidal(timesteps)
        x = self.mlp(x)
        return x


class PositionalEmbedding2D(nn.Module):
    """
    2D positional embedding for spatial features.

    Adds learnable position information to feature maps.
    """

    def __init__(self, channels: int, height: int, width: int):
        """
        Args:
            channels: Number of channels
            height: Feature map height
            width: Feature map width
        """
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, channels, height, width))
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional embedding to input.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Output tensor of same shape
        """
        return x + self.pos_embed

"""
Building blocks for U-Net architecture.
Includes ResBlock, DownBlock, UpBlock, and related modules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .attention import AttentionBlock


class ResBlock(nn.Module):
    """
    Residual block with time embedding injection.

    Structure:
        GroupNorm -> SiLU -> Conv -> GroupNorm -> SiLU -> Conv
        with time embedding added after first conv and skip connection.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        dropout: float = 0.0,
        use_scale_shift_norm: bool = True,
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            time_embed_dim: Dimension of time embedding
            dropout: Dropout probability
            use_scale_shift_norm: Use scale-shift for time conditioning
        """
        super().__init__()
        self.use_scale_shift_norm = use_scale_shift_norm

        # First conv block
        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Time embedding projection
        time_out_dim = out_channels * 2 if use_scale_shift_norm else out_channels
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_out_dim),
        )

        # Second conv block
        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Skip connection
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C_in, H, W)
            time_embed: Time embedding (B, time_embed_dim)

        Returns:
            Output tensor (B, C_out, H, W)
        """
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Add time embedding
        time_out = self.time_mlp(time_embed)
        time_out = time_out[:, :, None, None]  # (B, C, 1, 1)

        if self.use_scale_shift_norm:
            scale, shift = time_out.chunk(2, dim=1)
            h = self.norm2(h) * (1 + scale) + shift
        else:
            h = h + time_out
            h = self.norm2(h)

        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.skip(x)


class DownBlock(nn.Module):
    """
    Downsampling block: ResBlocks + optional Attention + Downsample.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        num_res_blocks: int = 2,
        dropout: float = 0.0,
        use_attention: bool = False,
        num_heads: int = 4,
        downsample: bool = True,
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            time_embed_dim: Dimension of time embedding
            num_res_blocks: Number of residual blocks
            dropout: Dropout probability
            use_attention: Whether to use attention
            num_heads: Number of attention heads
            downsample: Whether to downsample at the end
        """
        super().__init__()

        self.res_blocks = nn.ModuleList()
        self.attn_blocks = nn.ModuleList()

        for i in range(num_res_blocks):
            in_ch = in_channels if i == 0 else out_channels
            self.res_blocks.append(
                ResBlock(in_ch, out_channels, time_embed_dim, dropout)
            )
            if use_attention:
                self.attn_blocks.append(
                    AttentionBlock(out_channels, num_heads, dropout=dropout)
                )
            else:
                self.attn_blocks.append(nn.Identity())

        self.downsample = None
        if downsample:
            self.downsample = nn.Conv2d(
                out_channels, out_channels, kernel_size=3, stride=2, padding=1
            )

    def forward(
        self, x: torch.Tensor, time_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, list]:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C_in, H, W)
            time_embed: Time embedding (B, time_embed_dim)

        Returns:
            Tuple of (output, skip_connections)
        """
        skip_connections = []

        for res_block, attn_block in zip(self.res_blocks, self.attn_blocks):
            x = res_block(x, time_embed)
            x = attn_block(x)
            skip_connections.append(x)

        if self.downsample is not None:
            x = self.downsample(x)

        return x, skip_connections


class UpBlock(nn.Module):
    """
    Upsampling block: Upsample + ResBlocks + optional Attention.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int,
        time_embed_dim: int,
        num_res_blocks: int = 2,
        dropout: float = 0.0,
        use_attention: bool = False,
        num_heads: int = 4,
        upsample: bool = True,
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            skip_channels: Number of channels from skip connection
            time_embed_dim: Dimension of time embedding
            num_res_blocks: Number of residual blocks
            dropout: Dropout probability
            use_attention: Whether to use attention
            num_heads: Number of attention heads
            upsample: Whether to upsample at the beginning
        """
        super().__init__()

        self.upsample = None
        if upsample:
            self.upsample = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            )

        self.res_blocks = nn.ModuleList()
        self.attn_blocks = nn.ModuleList()

        for i in range(num_res_blocks):
            if i == 0:
                in_ch = in_channels + skip_channels
            else:
                in_ch = out_channels + skip_channels
            self.res_blocks.append(
                ResBlock(in_ch, out_channels, time_embed_dim, dropout)
            )
            if use_attention:
                self.attn_blocks.append(
                    AttentionBlock(out_channels, num_heads, dropout=dropout)
                )
            else:
                self.attn_blocks.append(nn.Identity())

    def forward(
        self,
        x: torch.Tensor,
        time_embed: torch.Tensor,
        skip_connections: list,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C_in, H, W)
            time_embed: Time embedding (B, time_embed_dim)
            skip_connections: List of skip connection tensors

        Returns:
            Output tensor (B, C_out, H, W)
        """
        if self.upsample is not None:
            x = self.upsample(x)

        for res_block, attn_block in zip(self.res_blocks, self.attn_blocks):
            skip = skip_connections.pop()
            x = torch.cat([x, skip], dim=1)
            x = res_block(x, time_embed)
            x = attn_block(x)

        return x


class MiddleBlock(nn.Module):
    """
    Middle block of U-Net: ResBlock + Attention + ResBlock.
    """

    def __init__(
        self,
        channels: int,
        time_embed_dim: int,
        dropout: float = 0.0,
        num_heads: int = 4,
    ):
        """
        Args:
            channels: Number of channels
            time_embed_dim: Dimension of time embedding
            dropout: Dropout probability
            num_heads: Number of attention heads
        """
        super().__init__()

        self.res1 = ResBlock(channels, channels, time_embed_dim, dropout)
        self.attn = AttentionBlock(channels, num_heads, dropout=dropout)
        self.res2 = ResBlock(channels, channels, time_embed_dim, dropout)

    def forward(self, x: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, H, W)
            time_embed: Time embedding (B, time_embed_dim)

        Returns:
            Output tensor (B, C, H, W)
        """
        x = self.res1(x, time_embed)
        x = self.attn(x)
        x = self.res2(x, time_embed)
        return x

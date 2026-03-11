"""
U-Net architecture for diffusion models.
Standard single-domain U-Net for noise prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List

from .embeddings import TimeEmbedding
from .attention import SelfAttention


class ResBlock(nn.Module):
    """Residual block with time embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels * 2),
        )

        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Time conditioning with scale and shift
        t_out = self.time_mlp(t_emb)[:, :, None, None]
        scale, shift = t_out.chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift

        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Self-attention block."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)

        # Reshape for attention: (B, C, H, W) -> (B, H*W, C)
        h = h.view(B, C, -1).permute(0, 2, 1)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.permute(0, 2, 1).view(B, C, H, W)

        return x + h


class DownBlock(nn.Module):
    """Encoder block: ResBlocks + optional attention + downsample."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        num_blocks: int = 2,
        use_attn: bool = False,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()

        for i in range(num_blocks):
            self.blocks.append(
                ResBlock(in_ch if i == 0 else out_ch, out_ch, time_dim, dropout)
            )
            self.attns.append(AttnBlock(out_ch, num_heads) if use_attn else nn.Identity())

        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        skips = []
        for block, attn in zip(self.blocks, self.attns):
            x = block(x, t_emb)
            x = attn(x)
            skips.append(x)

        x = self.downsample(x)
        return x, skips


class UpBlock(nn.Module):
    """Decoder block: upsample + ResBlocks with skip connections + optional attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        skip_ch: int,
        time_dim: int,
        num_blocks: int = 2,
        use_attn: bool = False,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
        )

        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()

        for i in range(num_blocks):
            # First block takes skip connection
            block_in = in_ch + skip_ch if i == 0 else out_ch + skip_ch
            self.blocks.append(
                ResBlock(block_in, out_ch, time_dim, dropout)
            )
            self.attns.append(AttnBlock(out_ch, num_heads) if use_attn else nn.Identity())

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        x = self.upsample(x)

        for block, attn in zip(self.blocks, self.attns):
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)
            x = block(x, t_emb)
            x = attn(x)

        return x


class UNet(nn.Module):
    """
    U-Net architecture for image-domain diffusion model.

    Takes noisy image and timestep, predicts noise.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attention_resolutions: Tuple[int, ...] = (32, 16),
        dropout: float = 0.1,
        num_heads: int = 4,
        image_size: int = 256,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_levels = len(channel_mult)

        time_embed_dim = base_channels * 4
        channels = [base_channels * m for m in channel_mult]

        # Time embedding
        self.time_embed = TimeEmbedding(base_channels, time_embed_dim)

        # Initial conv
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        in_ch = base_channels
        current_res = image_size

        for i, out_ch in enumerate(channels[:-1]):
            use_attn = current_res in attention_resolutions
            self.down_blocks.append(
                DownBlock(in_ch, out_ch, time_embed_dim, num_res_blocks, use_attn, num_heads, dropout)
            )
            in_ch = out_ch
            current_res //= 2

        # Bottleneck (no downsample)
        self.bottleneck = nn.ModuleList([
            ResBlock(in_ch, channels[-1], time_embed_dim, dropout),
            AttnBlock(channels[-1], num_heads),
            ResBlock(channels[-1], channels[-1], time_embed_dim, dropout),
        ])
        in_ch = channels[-1]

        # Decoder
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(channels[:-1]))

        for i, out_ch in enumerate(reversed_channels):
            skip_ch = reversed_channels[i] if i < len(reversed_channels) else base_channels
            use_attn = current_res in attention_resolutions
            self.up_blocks.append(
                UpBlock(in_ch, out_ch, skip_ch, time_embed_dim, num_res_blocks, use_attn, num_heads, dropout)
            )
            in_ch = out_ch
            current_res *= 2

        # Output
        self.output_norm = nn.GroupNorm(32, in_ch)
        self.output_conv = nn.Conv2d(in_ch, out_channels, 3, padding=1)

        # Initialize final conv to zero
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # Time embedding
        t_emb = self.time_embed(timesteps)

        # Initial conv
        h = self.input_conv(x)

        # Encoder
        all_skips = []
        for down_block in self.down_blocks:
            h, skips = down_block(h, t_emb)
            all_skips.append(skips)

        # Bottleneck
        for block in self.bottleneck:
            if isinstance(block, ResBlock):
                h = block(h, t_emb)
            else:
                h = block(h)

        # Decoder
        for up_block, skips in zip(self.up_blocks, reversed(all_skips)):
            h = up_block(h, t_emb, skips)

        # Output
        h = self.output_norm(h)
        h = F.silu(h)
        out = self.output_conv(h)

        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

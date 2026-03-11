"""
Dual-domain U-Net architecture for MRI synthesis.
Combines image-space and k-space information through cross-domain attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List

from .embeddings import TimeEmbedding
from .unet import ResBlock, AttnBlock, DownBlock, UpBlock


class KSpaceEncoder(nn.Module):
    """Encoder for k-space domain features."""

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 64,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 4),
        time_embed_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()

        channels = [base_channels * m for m in channel_mult]

        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        self.blocks = nn.ModuleList()
        in_ch = base_channels

        for i, out_ch in enumerate(channels):
            is_last = (i == len(channels) - 1)

            # ResBlock
            self.blocks.append(ResBlock(in_ch, out_ch, time_embed_dim, dropout))
            in_ch = out_ch

            # Downsample (except last)
            if not is_last:
                self.blocks.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))

    def forward(self, kspace: torch.Tensor, t_emb: torch.Tensor) -> List[torch.Tensor]:
        h = self.input_conv(kspace)
        features = []

        for block in self.blocks:
            if isinstance(block, ResBlock):
                h = block(h, t_emb)
                features.append(h)
            else:
                h = block(h)

        return features


class CrossDomainFusion(nn.Module):
    """Cross-domain attention: image queries k-space."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()

        self.norm_img = nn.GroupNorm(32, channels)
        self.norm_ksp = nn.GroupNorm(32, channels)

        self.cross_attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

        self.mlp = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.Conv2d(channels, channels, 1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, img_feat: torch.Tensor, ksp_feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img_feat.shape

        # Normalize
        q = self.norm_img(img_feat).view(B, C, -1).permute(0, 2, 1)  # (B, HW, C)
        kv = self.norm_ksp(ksp_feat).view(B, C, -1).permute(0, 2, 1)

        # Cross attention
        out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        out = out.permute(0, 2, 1).view(B, C, H, W)

        # Residual + MLP
        out = img_feat + out
        out = out + self.mlp(out)

        return out


class DualDomainUNet(nn.Module):
    """
    Dual-domain U-Net for MRI diffusion.

    Parallel image encoder and k-space encoder with cross-domain fusion.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        kspace_channels: int = 2,
        base_channels: int = 64,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attention_resolutions: Tuple[int, ...] = (32, 16),
        dropout: float = 0.1,
        num_heads: int = 4,
        image_size: int = 256,
    ):
        super().__init__()

        self.num_levels = len(channel_mult)
        time_embed_dim = base_channels * 4
        channels = [base_channels * m for m in channel_mult]

        # Time embedding
        self.time_embed = TimeEmbedding(base_channels, time_embed_dim)

        # Image encoder
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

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

        # K-space encoder
        self.kspace_encoder = KSpaceEncoder(
            in_channels=kspace_channels,
            base_channels=base_channels,
            channel_mult=channel_mult,
            time_embed_dim=time_embed_dim,
            dropout=dropout,
        )

        # Cross-domain fusion at bottleneck
        self.cross_fusion = CrossDomainFusion(channels[-1], num_heads)

        # Bottleneck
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
            skip_ch = reversed_channels[i]
            use_attn = current_res in attention_resolutions
            self.up_blocks.append(
                UpBlock(in_ch, out_ch, skip_ch, time_embed_dim, num_res_blocks, use_attn, num_heads, dropout)
            )
            in_ch = out_ch
            current_res *= 2

        # Output
        self.output_norm = nn.GroupNorm(32, in_ch)
        self.output_conv = nn.Conv2d(in_ch, out_channels, 3, padding=1)

        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        kspace: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Time embedding
        t_emb = self.time_embed(timesteps)

        # Image encoder
        h = self.input_conv(x)

        all_skips = []
        for down_block in self.down_blocks:
            h, skips = down_block(h, t_emb)
            all_skips.append(skips)

        # K-space encoder + cross-domain fusion
        if kspace is not None:
            ksp_features = self.kspace_encoder(kspace, t_emb)
            # Fuse at bottleneck
            h = self.cross_fusion(h, ksp_features[-1])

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

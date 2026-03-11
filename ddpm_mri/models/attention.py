"""
Attention modules for U-Net architecture.
Includes self-attention and cross-attention mechanisms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class SelfAttention(nn.Module):
    """
    Self-attention layer for 2D feature maps.

    Uses multi-head attention with spatial positions as sequence.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
    ):
        """
        Args:
            channels: Number of input/output channels
            num_heads: Number of attention heads
            head_dim: Dimension per head (default: channels // num_heads)
            dropout: Dropout probability
        """
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = head_dim or (channels // num_heads)
        self.inner_dim = self.num_heads * self.head_dim
        self.scale = self.head_dim ** -0.5

        # Layer norm before attention
        self.norm = nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)

        # QKV projections
        self.to_qkv = nn.Conv2d(channels, self.inner_dim * 3, kernel_size=1, bias=False)

        # Output projection
        self.to_out = nn.Sequential(
            nn.Conv2d(self.inner_dim, channels, kernel_size=1),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply self-attention.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Output tensor of same shape
        """
        B, C, H, W = x.shape
        residual = x

        # Normalize
        x = self.norm(x)

        # Compute Q, K, V
        qkv = self.to_qkv(x)
        qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, B, heads, seq, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each: (B, heads, seq, head_dim)

        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Apply attention to values
        out = torch.matmul(attn, v)  # (B, heads, seq, head_dim)

        # Reshape back
        out = out.permute(0, 1, 3, 2)  # (B, heads, head_dim, seq)
        out = out.reshape(B, self.inner_dim, H, W)

        # Output projection
        out = self.to_out(out)

        return out + residual


class CrossAttention(nn.Module):
    """
    Cross-attention layer for attending to external context.

    Query comes from one source, Key and Value from another.
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        num_heads: int = 4,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
    ):
        """
        Args:
            query_dim: Dimension of query features
            context_dim: Dimension of context features (default: same as query_dim)
            num_heads: Number of attention heads
            head_dim: Dimension per head
            dropout: Dropout probability
        """
        super().__init__()
        context_dim = context_dim or query_dim
        self.num_heads = num_heads
        self.head_dim = head_dim or (query_dim // num_heads)
        self.inner_dim = self.num_heads * self.head_dim
        self.scale = self.head_dim ** -0.5

        # Layer norms
        self.norm_q = nn.GroupNorm(num_groups=32, num_channels=query_dim, eps=1e-6)
        self.norm_kv = nn.GroupNorm(num_groups=32, num_channels=context_dim, eps=1e-6)

        # Projections
        self.to_q = nn.Conv2d(query_dim, self.inner_dim, kernel_size=1, bias=False)
        self.to_k = nn.Conv2d(context_dim, self.inner_dim, kernel_size=1, bias=False)
        self.to_v = nn.Conv2d(context_dim, self.inner_dim, kernel_size=1, bias=False)

        # Output projection
        self.to_out = nn.Sequential(
            nn.Conv2d(self.inner_dim, query_dim, kernel_size=1),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Apply cross-attention.

        Args:
            x: Query tensor of shape (B, C_q, H, W)
            context: Context tensor of shape (B, C_ctx, H, W)

        Returns:
            Output tensor of shape (B, C_q, H, W)
        """
        B, C, H, W = x.shape
        residual = x

        # Normalize
        x = self.norm_q(x)
        context = self.norm_kv(context)

        # Compute Q from x, K and V from context
        q = self.to_q(x).reshape(B, self.num_heads, self.head_dim, H * W)
        k = self.to_k(context).reshape(B, self.num_heads, self.head_dim, H * W)
        v = self.to_v(context).reshape(B, self.num_heads, self.head_dim, H * W)

        # Transpose for attention
        q = q.permute(0, 1, 3, 2)  # (B, heads, seq, head_dim)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)

        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Apply attention
        out = torch.matmul(attn, v)  # (B, heads, seq, head_dim)

        # Reshape back
        out = out.permute(0, 1, 3, 2)  # (B, heads, head_dim, seq)
        out = out.reshape(B, self.inner_dim, H, W)

        # Output projection
        out = self.to_out(out)

        return out + residual


class LinearAttention(nn.Module):
    """
    Linear attention with O(N) complexity instead of O(N²).

    Useful for higher resolution feature maps.
    """

    def __init__(self, channels: int, num_heads: int = 4):
        """
        Args:
            channels: Number of input/output channels
            num_heads: Number of attention heads
        """
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)
        self.to_qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.to_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply linear attention.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Output tensor of same shape
        """
        B, C, H, W = x.shape
        residual = x

        x = self.norm(x)

        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape for multi-head
        q = q.reshape(B, self.num_heads, self.head_dim, H * W)
        k = k.reshape(B, self.num_heads, self.head_dim, H * W)
        v = v.reshape(B, self.num_heads, self.head_dim, H * W)

        # Apply softmax to Q and K separately (kernel trick)
        q = F.softmax(q, dim=-1)
        k = F.softmax(k, dim=-2)

        # Linear attention: O(N) instead of O(N²)
        # context = k @ v.transpose(-2, -1)  # (B, heads, head_dim, head_dim)
        # out = q @ context  # (B, heads, head_dim, seq)
        context = torch.einsum('bhdn,bhen->bhde', k, v)
        out = torch.einsum('bhdn,bhde->bhen', q, context)

        # Reshape back
        out = out.reshape(B, C, H, W)
        out = self.to_out(out)

        return out + residual


class AttentionBlock(nn.Module):
    """
    Attention block combining self-attention with optional cross-attention.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        use_cross_attention: bool = False,
        context_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_linear_attention: bool = False,
    ):
        """
        Args:
            channels: Number of input/output channels
            num_heads: Number of attention heads
            use_cross_attention: Whether to include cross-attention
            context_dim: Dimension of cross-attention context
            dropout: Dropout probability
            use_linear_attention: Use linear attention instead of quadratic
        """
        super().__init__()

        if use_linear_attention:
            self.self_attn = LinearAttention(channels, num_heads)
        else:
            self.self_attn = SelfAttention(channels, num_heads, dropout=dropout)

        self.cross_attn = None
        if use_cross_attention:
            self.cross_attn = CrossAttention(
                channels, context_dim, num_heads, dropout=dropout
            )

    def forward(
        self, x: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply attention block.

        Args:
            x: Input tensor of shape (B, C, H, W)
            context: Optional context for cross-attention (B, C_ctx, H, W)

        Returns:
            Output tensor of same shape
        """
        x = self.self_attn(x)

        if self.cross_attn is not None and context is not None:
            x = self.cross_attn(x, context)

        return x

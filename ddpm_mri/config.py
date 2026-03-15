"""
Configuration and hyperparameters for DDPM MRI synthesis.
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional
import torch


@dataclass
class DataConfig:
    """Data loading configuration."""
    mat_dir: str = "SIAT_MRIdata200-master/SIAT_MRIdata200"
    processed_data_path: str = "processed_data/mri_dataset.npy"
    image_size: int = 256
    original_kspace_shape: Tuple[int, int] = (270, 256)
    # Increase workers for GPU cluster
    num_workers: int = 8 if torch.cuda.is_available() else 4
    pin_memory: bool = True
    # Prefetch factor for faster data loading
    prefetch_factor: int = 4


@dataclass
class ModelConfig:
    """U-Net model configuration."""
    in_channels: int = 1  # Image domain input
    out_channels: int = 1  # Noise prediction output
    kspace_channels: int = 2  # K-space (real + imaginary)

    # U-Net architecture
    base_channels: int = 64
    channel_mult: Tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2

    # Attention configuration
    attention_resolutions: Tuple[int, ...] = (32, 16)  # Apply attention at these spatial sizes
    num_heads: int = 4

    # Time embedding
    time_embed_dim: int = 256

    # Regularization
    dropout: float = 0.1

    # Dual-domain fusion
    use_dual_domain: bool = True
    cross_attention_dim: int = 256


@dataclass
class DiffusionConfig:
    """Diffusion process configuration."""
    num_timesteps: int = 1000
    beta_schedule: str = "cosine"  # "linear" or "cosine"

    # Linear schedule parameters
    beta_start: float = 1e-4
    beta_end: float = 0.02

    # Loss weights
    noise_loss_weight: float = 1.0
    kspace_consistency_weight: float = 0.1


@dataclass
class TrainingConfig:
    """Training configuration."""
    # A100 40GB can handle much larger batches
    batch_size: int = 32 if torch.cuda.is_available() else 8
    gradient_accumulation_steps: int = 2 if torch.cuda.is_available() else 4  # Effective batch size = 64
    learning_rate: float = 2e-4 if torch.cuda.is_available() else 1e-4  # Can use higher LR with larger batch
    weight_decay: float = 0.0

    num_epochs: int = 500
    warmup_steps: int = 1000

    # EMA
    ema_decay: float = 0.9999
    ema_update_every: int = 10

    # Mixed precision
    use_amp: bool = True

    # Logging and checkpointing
    log_every: int = 100
    sample_every: int = 25  # More frequent samples on GPU
    save_every: int = 25  # More frequent checkpoints
    num_samples: int = 16 if torch.cuda.is_available() else 8

    # Paths
    checkpoint_dir: str = "checkpoints"
    sample_dir: str = "samples"
    log_dir: str = "logs"

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    # GPU optimizations
    use_cudnn_benchmark: bool = True
    use_tf32: bool = True  # A100 TensorFloat-32 support
    use_compile: bool = False  # torch.compile (PyTorch 2.0+) - set True for extra speed


@dataclass
class SamplingConfig:
    """Sampling configuration."""
    num_samples: int = 16
    use_ddim: bool = False
    ddim_steps: int = 50
    ddim_eta: float = 0.0  # 0 for deterministic, 1 for stochastic
    guidance_scale: float = 1.0  # No classifier-free guidance by default


@dataclass
class Config:
    """Master configuration combining all sub-configs."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    # Random seed
    seed: int = 42


def get_config() -> Config:
    """Get default configuration."""
    return Config()

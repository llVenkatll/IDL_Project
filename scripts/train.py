#!/usr/bin/env python3
"""
Training script for DDPM MRI synthesis.
"""

import argparse
import sys
import os
import random
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddpm_mri.config import Config, get_config
from ddpm_mri.data import get_dataloader
from ddpm_mri.models import UNet, DualDomainUNet
from ddpm_mri.diffusion import DDPM
from ddpm_mri.training import Trainer


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_gpu_info():
    """Print GPU information if available."""
    if torch.cuda.is_available():
        print("\n" + "=" * 60)
        print("GPU Information")
        print("=" * 60)
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"  Compute Capability: {props.major}.{props.minor}")
            print(f"  Multi-Processor Count: {props.multi_processor_count}")
        print("=" * 60 + "\n")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train DDPM for MRI synthesis")

    # Model
    parser.add_argument(
        "--use-dual-domain",
        action="store_true",
        help="Use dual-domain U-Net (image + k-space)",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=64,
        help="Base channel count for U-Net",
    )

    # Data
    parser.add_argument(
        "--data-path",
        type=str,
        default="processed_data/mri_dataset.npy",
        help="Path to processed dataset",
    )
    parser.add_argument(
        "--mat-dir",
        type=str,
        default="SIAT_MRIdata200-master/SIAT_MRIdata200",
        help="Path to raw .mat files (if data-path doesn't exist)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Image size",
    )

    # Training
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=500,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )

    # Diffusion
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000,
        help="Number of diffusion timesteps",
    )
    parser.add_argument(
        "--beta-schedule",
        type=str,
        default="cosine",
        choices=["linear", "cosine"],
        help="Beta schedule type",
    )

    # Misc
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda/mps/cpu)",
    )

    # GPU-specific options
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile (enabled by default on CUDA)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for faster training (PyTorch 2.0+)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of data loading workers",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Print GPU info first
    print_gpu_info()

    # Set seed
    set_seed(args.seed)

    # Get config and update with args
    config = get_config()
    config.seed = args.seed

    # Update data config
    config.data.processed_data_path = args.data_path
    config.data.mat_dir = args.mat_dir
    config.data.image_size = args.image_size
    if args.num_workers is not None:
        config.data.num_workers = args.num_workers

    # Update model config
    config.model.use_dual_domain = args.use_dual_domain
    config.model.base_channels = args.base_channels

    # Update training config
    config.training.batch_size = args.batch_size
    config.training.num_epochs = args.epochs
    config.training.learning_rate = args.lr
    config.training.gradient_accumulation_steps = args.grad_accum

    if args.device:
        config.training.device = args.device

    # Handle torch.compile option
    if args.compile:
        config.training.use_compile = True
    elif args.no_compile:
        config.training.use_compile = False

    # Update diffusion config
    config.diffusion.num_timesteps = args.timesteps
    config.diffusion.beta_schedule = args.beta_schedule

    # Print config
    print("=" * 60)
    print("DDPM MRI Synthesis Training")
    print("=" * 60)
    print(f"Device: {config.training.device}")
    print(f"Dual-domain: {config.model.use_dual_domain}")
    print(f"Base channels: {config.model.base_channels}")
    print(f"Image size: {config.data.image_size}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Gradient accumulation: {config.training.gradient_accumulation_steps}")
    print(f"Effective batch size: {config.training.batch_size * config.training.gradient_accumulation_steps}")
    print(f"Epochs: {config.training.num_epochs}")
    print(f"Learning rate: {config.training.learning_rate}")
    print(f"Timesteps: {config.diffusion.num_timesteps}")
    print(f"Beta schedule: {config.diffusion.beta_schedule}")
    print("=" * 60)

    # Create dataloader
    print("\nLoading data...")
    train_dataloader = get_dataloader(config, split="train")
    print(f"Dataset size: {len(train_dataloader.dataset)}")
    print(f"Batches per epoch: {len(train_dataloader)}")

    # Create model
    print("\nCreating model...")
    if config.model.use_dual_domain:
        model = DualDomainUNet(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            kspace_channels=config.model.kspace_channels,
            base_channels=config.model.base_channels,
            channel_mult=config.model.channel_mult,
            num_res_blocks=config.model.num_res_blocks,
            attention_resolutions=config.model.attention_resolutions,
            dropout=config.model.dropout,
            num_heads=config.model.num_heads,
            image_size=config.data.image_size,
        )
    else:
        model = UNet(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            base_channels=config.model.base_channels,
            channel_mult=config.model.channel_mult,
            num_res_blocks=config.model.num_res_blocks,
            attention_resolutions=config.model.attention_resolutions,
            dropout=config.model.dropout,
            num_heads=config.model.num_heads,
            image_size=config.data.image_size,
        )

    print(f"Model parameters: {model.count_parameters():,}")

    # Create DDPM
    ddpm = DDPM(
        model=model,
        num_timesteps=config.diffusion.num_timesteps,
        beta_schedule=config.diffusion.beta_schedule,
        noise_loss_weight=config.diffusion.noise_loss_weight,
        kspace_consistency_weight=config.diffusion.kspace_consistency_weight if config.model.use_dual_domain else 0.0,
        device=config.training.device,
    )

    # Create trainer
    trainer = Trainer(
        ddpm=ddpm,
        train_dataloader=train_dataloader,
        config=config,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    print("\nStarting training...")
    trainer.train()


if __name__ == "__main__":
    main()

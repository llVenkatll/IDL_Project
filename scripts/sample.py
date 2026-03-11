#!/usr/bin/env python3
"""
Sampling script for generating MRI images from trained DDPM.
"""

import argparse
import sys
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddpm_mri.models import UNet, DualDomainUNet
from ddpm_mri.sampling import DDPMSampler, DDIMSampler, create_sampler


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate MRI samples from trained DDPM")

    # Checkpoint
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )

    # Sampling
    parser.add_argument(
        "--num-samples",
        type=int,
        default=16,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="ddpm",
        choices=["ddpm", "ddim"],
        help="Sampler type",
    )
    parser.add_argument(
        "--ddim-steps",
        type=int,
        default=50,
        help="Number of DDIM steps (only for ddim sampler)",
    )
    parser.add_argument(
        "--ddim-eta",
        type=float,
        default=0.0,
        help="DDIM eta (0=deterministic, 1=stochastic)",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="generated_samples",
        help="Output directory",
    )
    parser.add_argument(
        "--save-individual",
        action="store_true",
        help="Save individual samples as separate files",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cuda/mps/cpu)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )

    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device):
    """Load model from checkpoint."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get config from checkpoint
    config = checkpoint.get("config", {})
    model_config = config.get("model", {})

    # Determine model type
    use_dual_domain = model_config.get("use_dual_domain", False)

    # Create model with saved config
    if use_dual_domain:
        model = DualDomainUNet(
            in_channels=model_config.get("in_channels", 1),
            out_channels=model_config.get("out_channels", 1),
            kspace_channels=model_config.get("kspace_channels", 2),
            base_channels=model_config.get("base_channels", 64),
            channel_mult=tuple(model_config.get("channel_mult", (1, 2, 4, 4))),
            num_res_blocks=model_config.get("num_res_blocks", 2),
            attention_resolutions=tuple(model_config.get("attention_resolutions", (32, 16))),
            dropout=0.0,  # No dropout during inference
            num_heads=model_config.get("num_heads", 4),
            image_size=256,
        )
    else:
        model = UNet(
            in_channels=model_config.get("in_channels", 1),
            out_channels=model_config.get("out_channels", 1),
            base_channels=model_config.get("base_channels", 64),
            channel_mult=tuple(model_config.get("channel_mult", (1, 2, 4, 4))),
            num_res_blocks=model_config.get("num_res_blocks", 2),
            attention_resolutions=tuple(model_config.get("attention_resolutions", (32, 16))),
            dropout=0.0,
            num_heads=model_config.get("num_heads", 4),
            image_size=256,
        )

    # Load weights (prefer EMA weights if available)
    if "ema_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["ema_state_dict"]["shadow"])
        print("Loaded EMA weights")
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Loaded model weights")

    model.to(device)
    model.eval()

    # Get diffusion config
    diffusion_config = config.get("diffusion", {})
    num_timesteps = diffusion_config.get("num_timesteps", 1000)
    beta_schedule = diffusion_config.get("beta_schedule", "cosine")

    return model, num_timesteps, beta_schedule


def save_samples_grid(samples: np.ndarray, output_path: str):
    """Save samples as a grid image."""
    num_samples = len(samples)
    nrow = int(np.ceil(np.sqrt(num_samples)))
    ncol = int(np.ceil(num_samples / nrow))

    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3, nrow * 3))
    axes = axes.flatten() if num_samples > 1 else [axes]

    for i, ax in enumerate(axes):
        if i < num_samples:
            ax.imshow(samples[i, 0], cmap="gray")
            ax.axis("off")
            ax.set_title(f"Sample {i + 1}")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved grid to {output_path}")


def save_individual_samples(samples: np.ndarray, output_dir: str):
    """Save individual samples as separate files."""
    for i, sample in enumerate(samples):
        # Save as PNG
        img = (sample[0] * 255).astype(np.uint8)
        from PIL import Image
        Image.fromarray(img).save(os.path.join(output_dir, f"sample_{i:04d}.png"))

        # Save as numpy
        np.save(os.path.join(output_dir, f"sample_{i:04d}.npy"), sample)

    print(f"Saved {len(samples)} individual samples to {output_dir}")


def main():
    args = parse_args()

    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print(f"Using device: {device}")

    # Set seed if specified
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        print(f"Using seed: {args.seed}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model, num_timesteps, beta_schedule = load_model_from_checkpoint(
        args.checkpoint, device
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create sampler
    sampler = create_sampler(
        model=model,
        sampler_type=args.sampler,
        num_timesteps=num_timesteps,
        beta_schedule=beta_schedule,
        device=device,
    )

    # Generate samples
    print(f"\nGenerating {args.num_samples} samples using {args.sampler.upper()}...")

    if args.sampler == "ddim":
        print(f"DDIM steps: {args.ddim_steps}, eta: {args.ddim_eta}")
        samples = sampler.sample(
            batch_size=args.num_samples,
            image_size=256,
            channels=1,
            ddim_steps=args.ddim_steps,
            eta=args.ddim_eta,
            progress_bar=True,
        )
    else:
        samples = sampler.sample(
            batch_size=args.num_samples,
            image_size=256,
            channels=1,
            progress_bar=True,
        )

    # Convert to numpy and normalize to [0, 1]
    samples = samples.cpu().numpy()
    samples = (samples + 1) / 2
    samples = np.clip(samples, 0, 1)

    print(f"\nGenerated samples shape: {samples.shape}")
    print(f"Value range: [{samples.min():.3f}, {samples.max():.3f}]")

    # Save grid
    grid_path = output_dir / f"samples_grid_{args.sampler}.png"
    save_samples_grid(samples, str(grid_path))

    # Save individual samples if requested
    if args.save_individual:
        individual_dir = output_dir / "individual"
        individual_dir.mkdir(exist_ok=True)
        save_individual_samples(samples, str(individual_dir))

    # Save as numpy array
    np.save(output_dir / f"samples_{args.sampler}.npy", samples)
    print(f"Saved samples array to {output_dir / f'samples_{args.sampler}.npy'}")

    print("\nDone!")


if __name__ == "__main__":
    main()

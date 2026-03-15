"""
Trainer for DDPM MRI synthesis.
"""

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
import json
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from .ema import EMA
from ..diffusion.ddpm import DDPM
from ..config import Config


class Trainer:
    """
    Trainer for DDPM diffusion model.

    Features:
        - Mixed precision training (AMP) - CUDA only
        - Gradient accumulation
        - EMA model weights
        - Cosine learning rate schedule with warmup
        - Checkpointing and sample generation
    """

    def __init__(
        self,
        ddpm: DDPM,
        train_dataloader: DataLoader,
        config: Config,
        val_dataloader: Optional[DataLoader] = None,
    ):
        """
        Args:
            ddpm: DDPM model instance
            train_dataloader: Training data loader
            config: Training configuration
            val_dataloader: Optional validation data loader
        """
        self.ddpm = ddpm
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config

        # Setup directories
        self.checkpoint_dir = Path(config.training.checkpoint_dir)
        self.sample_dir = Path(config.training.sample_dir)
        self.log_dir = Path(config.training.log_dir)

        for dir_path in [self.checkpoint_dir, self.sample_dir, self.log_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Device
        self.device = torch.device(config.training.device)
        self.ddpm.to(self.device)

        # GPU optimizations
        if torch.cuda.is_available() and "cuda" in str(self.device):
            # Enable cuDNN benchmark for faster convolutions
            if getattr(config.training, 'use_cudnn_benchmark', True):
                torch.backends.cudnn.benchmark = True
                print("cuDNN benchmark enabled")

            # Enable TF32 for A100/Ampere GPUs (faster matmul/conv)
            if getattr(config.training, 'use_tf32', True):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                print("TF32 enabled for Ampere GPUs")

            # Optional: torch.compile for PyTorch 2.0+
            if getattr(config.training, 'use_compile', False):
                try:
                    self.ddpm.model = torch.compile(self.ddpm.model, mode="reduce-overhead")
                    print("torch.compile enabled")
                except Exception as e:
                    print(f"torch.compile not available: {e}")

        # Optimizer
        self.optimizer = AdamW(
            self.ddpm.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        # Learning rate scheduler with warmup
        num_training_steps = len(train_dataloader) * config.training.num_epochs
        warmup_steps = config.training.warmup_steps

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_training_steps - warmup_steps,
            eta_min=1e-6,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        # Mixed precision - only on CUDA
        self.use_amp = config.training.use_amp and torch.cuda.is_available() and "cuda" in str(self.device)
        self.scaler = None
        if self.use_amp:
            try:
                from torch.cuda.amp import GradScaler
                self.scaler = GradScaler()
            except ImportError:
                self.use_amp = False

        # EMA
        self.ema = EMA(
            self.ddpm.model,
            decay=config.training.ema_decay,
            update_every=config.training.ema_update_every,
            device=self.device,
        )

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_loss = float("inf")

        # Logging
        self.train_losses = []
        self.val_losses = []

    def train(self):
        """Run full training loop."""
        config = self.config.training

        print(f"Starting training for {config.num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"AMP enabled: {self.use_amp}")
        print(f"Model parameters: {self.ddpm.model.count_parameters():,}")

        for epoch in range(self.current_epoch, config.num_epochs):
            self.current_epoch = epoch

            # Train epoch
            train_loss = self._train_epoch()
            self.train_losses.append(train_loss)

            # Validation
            val_loss = None
            if self.val_dataloader is not None:
                val_loss = self._validate()
                self.val_losses.append(val_loss)

            # Logging
            log_str = f"Epoch {epoch + 1}/{config.num_epochs} | Train Loss: {train_loss:.6f}"
            if val_loss is not None:
                log_str += f" | Val Loss: {val_loss:.6f}"
            log_str += f" | LR: {self.scheduler.get_last_lr()[0]:.2e}"
            print(log_str)

            # Generate samples
            if (epoch + 1) % config.sample_every == 0:
                self._generate_samples(epoch + 1)

            # Save checkpoint
            if (epoch + 1) % config.save_every == 0:
                self._save_checkpoint(epoch + 1)

            # Save best model
            current_loss = val_loss if val_loss is not None else train_loss
            if current_loss < self.best_loss:
                self.best_loss = current_loss
                self._save_checkpoint(epoch + 1, is_best=True)

        # Final checkpoint
        self._save_checkpoint(config.num_epochs, is_final=True)
        self._save_training_curves()

        print("Training complete!")

    def _train_epoch(self) -> float:
        """Train for one epoch."""
        self.ddpm.model.train()
        total_loss = 0.0
        num_batches = 0

        config = self.config.training
        grad_accum_steps = config.gradient_accumulation_steps

        pbar = tqdm(self.train_dataloader, desc=f"Epoch {self.current_epoch + 1}")

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(pbar):
            # Get data
            images = batch["image"].to(self.device)
            kspace = batch["kspace"].to(self.device) if "kspace" in batch else None

            # Forward pass with optional mixed precision
            if self.use_amp and self.scaler is not None:
                from torch.cuda.amp import autocast
                with autocast():
                    losses = self.ddpm(images, kspace)
                    loss = losses["loss"] / grad_accum_steps
                self.scaler.scale(loss).backward()
            else:
                losses = self.ddpm(images, kspace)
                loss = losses["loss"] / grad_accum_steps
                loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % grad_accum_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.ddpm.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.ddpm.model.parameters(), 1.0)
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.scheduler.step()
                self.ema.update()
                self.global_step += 1

            total_loss += losses["loss"].item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{losses['loss'].item():.4f}",
                "noise": f"{losses['noise_loss'].item():.4f}",
            })

        return total_loss / num_batches

    @torch.no_grad()
    def _validate(self) -> float:
        """Validate model."""
        self.ddpm.model.eval()
        total_loss = 0.0
        num_batches = 0

        # Use EMA weights for validation
        self.ema.apply_shadow()

        for batch in self.val_dataloader:
            images = batch["image"].to(self.device)
            kspace = batch["kspace"].to(self.device) if "kspace" in batch else None

            losses = self.ddpm(images, kspace)
            total_loss += losses["loss"].item()
            num_batches += 1

        # Restore training weights
        self.ema.restore()

        return total_loss / num_batches

    @torch.no_grad()
    def _generate_samples(self, epoch: int):
        """Generate and save sample images."""
        self.ddpm.model.eval()
        self.ema.apply_shadow()

        num_samples = self.config.training.num_samples
        image_size = self.config.data.image_size

        # Generate in batches - larger on CUDA, smaller on MPS
        if torch.cuda.is_available() and "cuda" in str(self.device):
            max_batch_size = 16  # A100 can handle more
        else:
            max_batch_size = 4  # Safe batch size for MPS
        all_samples = []

        print(f"Generating {num_samples} samples (batch size {max_batch_size})...")

        remaining = num_samples
        while remaining > 0:
            batch_size = min(remaining, max_batch_size)
            batch_samples = self.ddpm.sample(
                batch_size=batch_size,
                image_size=image_size,
                channels=1,
                progress_bar=(remaining == num_samples),  # Only show progress for first batch
            )
            all_samples.append(batch_samples)
            remaining -= batch_size

            # Clear cache between batches
            if hasattr(torch.mps, 'empty_cache'):
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

        samples = torch.cat(all_samples, dim=0)
        self.ema.restore()

        # Save as grid
        self._save_sample_grid(samples, epoch)

    def _save_sample_grid(self, samples: torch.Tensor, epoch: int):
        """Save samples as image grid."""
        samples = samples.cpu().numpy()
        num_samples = len(samples)

        # Convert from [-1, 1] to [0, 1]
        samples = (samples + 1) / 2
        samples = np.clip(samples, 0, 1)

        # Create grid
        nrow = int(np.ceil(np.sqrt(num_samples)))
        ncol = int(np.ceil(num_samples / nrow))

        _, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3, nrow * 3))
        axes = axes.flatten() if num_samples > 1 else [axes]

        for i, ax in enumerate(axes):
            if i < num_samples:
                ax.imshow(samples[i, 0], cmap="gray")
                ax.axis("off")
            else:
                ax.axis("off")

        plt.tight_layout()
        save_path = self.sample_dir / f"samples_epoch_{epoch:04d}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Saved samples to {save_path}")

    def _save_checkpoint(self, epoch: int, is_best: bool = False, is_final: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.ddpm.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "ema_state_dict": self.ema.state_dict(),
            "best_loss": self.best_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "config": {
                "model": vars(self.config.model),
                "diffusion": vars(self.config.diffusion),
                "training": vars(self.config.training),
            },
        }

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        # Save periodic checkpoint
        if not is_best and not is_final:
            save_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            torch.save(checkpoint, save_path)
            print(f"Saved checkpoint to {save_path}")

        # Save best model
        if is_best:
            save_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, save_path)
            print(f"Saved best model to {save_path}")

        # Save final model
        if is_final:
            save_path = self.checkpoint_dir / "final_model.pt"
            torch.save(checkpoint, save_path)
            print(f"Saved final model to {save_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.ddpm.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.ema.load_state_dict(checkpoint["ema_state_dict"])

        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_loss = checkpoint["best_loss"]
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])

        print(f"Loaded checkpoint from {checkpoint_path}")
        print(f"Resuming from epoch {self.current_epoch}")

    def _save_training_curves(self):
        """Save training loss curves."""
        _, ax = plt.subplots(figsize=(10, 6))

        epochs = range(1, len(self.train_losses) + 1)
        ax.plot(epochs, self.train_losses, label="Train Loss", color="blue")

        if self.val_losses:
            ax.plot(epochs, self.val_losses, label="Val Loss", color="orange")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training Curves")
        ax.legend()
        ax.grid(True, alpha=0.3)

        save_path = self.log_dir / "training_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        # Also save as JSON
        curves = {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }
        json_path = self.log_dir / "training_curves.json"
        with open(json_path, "w") as f:
            json.dump(curves, f, indent=2)

        print(f"Saved training curves to {save_path}")

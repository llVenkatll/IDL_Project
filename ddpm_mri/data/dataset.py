"""
Dual-domain MRI dataset for DDPM training.
Provides both image-domain and k-space representations.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import scipy.io as sio
import glob
import os
from typing import Tuple, Optional, Dict, Any, List
from pathlib import Path

from .kspace_utils import (
    image_to_kspace,
    complex_to_2ch,
    normalize_kspace,
    np_image_to_kspace,
    np_complex_to_2ch,
)
from .transforms import Compose, get_train_transforms, get_val_transforms


class DualDomainMRIDataset(Dataset):
    """
    Dataset that provides both image and k-space representations of MRI data.

    For each sample, returns:
        - image: (1, H, W) tensor normalized to [-1, 1]
        - kspace: (2, H, W) tensor (real, imaginary channels) normalized to [-1, 1]
    """

    def __init__(
        self,
        data_path: Optional[str] = None,
        mat_dir: Optional[str] = None,
        image_size: int = 256,
        transform: Optional[Compose] = None,
        precompute_kspace: bool = True,
        return_raw_kspace: bool = False,
    ):
        """
        Initialize the dataset.

        Args:
            data_path: Path to preprocessed .npy file with images
            mat_dir: Directory containing raw .mat files (alternative to data_path)
            image_size: Target image size (assumes square images)
            transform: Data augmentation transforms
            precompute_kspace: Whether to precompute k-space at init (saves time during training)
            return_raw_kspace: Whether to also return raw (unnormalized) k-space
        """
        self.image_size = image_size
        self.transform = transform
        self.return_raw_kspace = return_raw_kspace

        if data_path is not None and os.path.exists(data_path):
            # Load preprocessed images
            self.images = np.load(data_path)
            print(f"Loaded {len(self.images)} images from {data_path}")
        elif mat_dir is not None:
            # Load from raw .mat files
            self.images = self._load_from_mat_files(mat_dir)
        else:
            raise ValueError("Either data_path or mat_dir must be provided")

        # Ensure correct shape (N, 1, H, W)
        if self.images.ndim == 3:
            self.images = self.images[:, np.newaxis, :, :]

        # Precompute k-space for all images
        self.kspace_data = None
        if precompute_kspace:
            self._precompute_kspace()

    def _load_from_mat_files(self, mat_dir: str) -> np.ndarray:
        """Load and preprocess images from .mat files."""
        from skimage.transform import resize

        mat_files = sorted(glob.glob(os.path.join(mat_dir, "*.mat")))
        if not mat_files:
            raise ValueError(f"No .mat files found in {mat_dir}")

        print(f"Loading {len(mat_files)} .mat files from {mat_dir}")

        images = []
        for mat_file in mat_files:
            data = sio.loadmat(mat_file)
            img = data['Img']  # Complex k-space data

            # Take magnitude (the raw data appears to be k-space)
            # Try IFFT first to get image
            img_reconstructed = np.fft.ifft2(np.fft.ifftshift(img))
            img_mag = np.abs(img_reconstructed)

            # If that doesn't work well, just take magnitude of raw data
            if img_mag.max() < 1e-6:
                img_mag = np.abs(img)

            # Resize to target size
            img_resized = resize(
                img_mag,
                (self.image_size, self.image_size),
                anti_aliasing=True,
                preserve_range=True
            ).astype(np.float32)

            # Normalize to [-1, 1]
            img_min, img_max = img_resized.min(), img_resized.max()
            if img_max - img_min > 1e-8:
                img_normalized = (img_resized - img_min) / (img_max - img_min)
                img_normalized = img_normalized * 2 - 1
            else:
                img_normalized = np.zeros_like(img_resized)

            images.append(img_normalized[np.newaxis, :, :])

        return np.stack(images, axis=0).astype(np.float32)

    def _precompute_kspace(self):
        """Precompute k-space for all images."""
        print("Precomputing k-space representations...")

        kspace_list = []
        for i in range(len(self.images)):
            img = self.images[i, 0]  # (H, W)

            # Convert to k-space
            kspace_complex = np_image_to_kspace(img)

            # Convert to 2-channel (real, imag)
            kspace_2ch = np_complex_to_2ch(kspace_complex)  # (2, H, W)

            kspace_list.append(kspace_2ch)

        self.kspace_data = np.stack(kspace_list, axis=0)  # (N, 2, H, W)

        # Compute global normalization statistics for k-space
        self.kspace_min = self.kspace_data.min(axis=(0, 2, 3), keepdims=True)
        self.kspace_max = self.kspace_data.max(axis=(0, 2, 3), keepdims=True)

        # Normalize k-space to [-1, 1]
        eps = 1e-8
        range_vals = self.kspace_max - self.kspace_min + eps
        self.kspace_data = (self.kspace_data - self.kspace_min) / range_vals
        self.kspace_data = self.kspace_data * 2 - 1
        self.kspace_data = self.kspace_data.astype(np.float32)

        print(f"K-space shape: {self.kspace_data.shape}")
        print(f"K-space range: [{self.kspace_data.min():.3f}, {self.kspace_data.max():.3f}]")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample.

        Returns:
            Dictionary containing:
                - 'image': (1, H, W) tensor in [-1, 1]
                - 'kspace': (2, H, W) tensor in [-1, 1]
        """
        # Get image
        image = torch.from_numpy(self.images[idx].copy())  # (1, H, W)

        # Get k-space
        if self.kspace_data is not None:
            kspace = torch.from_numpy(self.kspace_data[idx].copy())  # (2, H, W)
        else:
            # Compute k-space on the fly
            kspace_complex = image_to_kspace(image)
            kspace = complex_to_2ch(kspace_complex)
            kspace, _, _ = normalize_kspace(kspace)

        # Apply transforms
        if self.transform is not None:
            image, kspace = self.transform(image, kspace)

        return {
            'image': image,
            'kspace': kspace,
        }


def get_dataloader(
    config: Any,
    split: str = "train",
    shuffle: Optional[bool] = None,
    augmentation_strength: str = "strong",
) -> DataLoader:
    """
    Create a DataLoader for the MRI dataset.

    Args:
        config: Configuration object
        split: "train" or "val"
        shuffle: Whether to shuffle (default: True for train, False for val)
        augmentation_strength: "light", "medium", or "strong" for training

    Returns:
        DataLoader instance
    """
    if shuffle is None:
        shuffle = (split == "train")

    # Get transforms
    if split == "train":
        transform = get_train_transforms(config, strength=augmentation_strength)
    else:
        transform = get_val_transforms(config)

    # Create dataset
    dataset = DualDomainMRIDataset(
        data_path=config.data.processed_data_path,
        mat_dir=config.data.mat_dir if not os.path.exists(config.data.processed_data_path) else None,
        image_size=config.data.image_size,
        transform=transform,
    )

    # Create dataloader with GPU optimizations
    dataloader_kwargs = {
        "batch_size": config.training.batch_size,
        "shuffle": shuffle,
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "drop_last": (split == "train"),
    }

    # Add prefetch_factor and persistent_workers for faster loading on GPU
    if config.data.num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = getattr(config.data, 'prefetch_factor', 2)
        dataloader_kwargs["persistent_workers"] = True

    dataloader = DataLoader(dataset, **dataloader_kwargs)

    return dataloader

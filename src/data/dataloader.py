"""
DataLoader utilities for training and validation.
"""

import torch
from torch.utils.data import DataLoader
from typing import Tuple
from src.data.dataset import InpaintingDataset
from src.data.augmentations import get_augmentation_pipeline


def create_dataloaders(
    train_image_dir: str,
    val_image_dir: str,
    mask_config: dict,
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: int = 256,
    augmentation_prob: float = 0.8,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.
    
    Args:
        train_image_dir: Directory with training images
        val_image_dir: Directory with validation images
        mask_config: Configuration for mask generation
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Target image size
        augmentation_prob: Probability of applying augmentations
    
    Returns:
        train_loader, val_loader
    """
    # Create augmentation pipelines
    train_transform = get_augmentation_pipeline(
        image_size=image_size,
        is_training=True,
        augmentation_prob=augmentation_prob
    )
    
    val_transform = get_augmentation_pipeline(
        image_size=image_size,
        is_training=False
    )
    
    # Create datasets
    train_dataset = InpaintingDataset(
        image_dir=train_image_dir,
        mask_config=mask_config,
        transform=train_transform
    )
    
    val_dataset = InpaintingDataset(
        image_dir=val_image_dir,
        mask_config=mask_config,
        transform=val_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

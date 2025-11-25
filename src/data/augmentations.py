"""
Data Augmentation Pipeline using Albumentations

Provides comprehensive augmentations for training:
- Geometric: rotation, flipping, scaling
- Color: brightness, contrast, saturation, hue
- Noise: Gaussian noise, blur
- Irregular mask generation
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import cv2
from typing import Dict, Tuple, Optional


def get_augmentation_pipeline(
    image_size: int = 256,
    is_training: bool = True,
    augmentation_prob: float = 0.8
) -> A.Compose:
    """
    Create augmentation pipeline for training or validation.
    
    Args:
        image_size: Target image size
        is_training: Whether to apply training augmentations
        augmentation_prob: Probability of applying augmentations
    
    Returns:
        Albumentations composition
    """
    if is_training:
        transforms = [
            # Resize and crop
            A.Resize(image_size + 32, image_size + 32),
            A.RandomCrop(image_size, image_size),
            
            # Geometric augmentations
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            A.Affine(
                translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
                scale=(0.9, 1.1),
                rotate=(-10, 10),
                p=0.3
            ),
            
            # Color augmentations
            A.OneOf([
                A.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1,
                    p=1.0
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=1.0
                ),
            ], p=augmentation_prob),
            
            # Noise and blur
            A.OneOf([
                A.GaussNoise(p=1.0),
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=7, p=1.0),
            ], p=0.3),
            
            # Normalize to [-1, 1]
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2(),
        ]
    else:
        # Validation: only resize and normalize
        transforms = [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2(),
        ]
    
    return A.Compose(transforms)

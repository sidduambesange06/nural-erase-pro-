"""
PyTorch Dataset for Image Inpainting

Loads images and generates irregular masks on-the-fly.
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import Tuple, Optional, Callable
from src.data.mask_generator import MaskGenerator


class InpaintingDataset(Dataset):
    """Dataset for image inpainting training."""
    
    def __init__(
        self,
        image_dir: str,
        mask_config: dict,
        transform: Optional[Callable] = None,
        mask_dir: Optional[str] = None,
    ):
        """
        Args:
            image_dir: Directory containing training images
            mask_config: Configuration for mask generation
            transform: Albumentations transform pipeline
            mask_dir: Optional directory with pre-generated masks
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        
        # Initialize mask generator
        self.mask_generator = MaskGenerator(**mask_config)
        
        # Get list of image files
        self.image_files = [
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
        ]
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {image_dir}")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            image: Original image (C, H, W)
            mask: Binary mask (1, H, W) - 1 for masked regions
            masked_image: Image with masked regions set to 0
        """
        # Load image
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)
        
        # Generate or load mask
        if self.mask_dir is not None:
            # Try to load pre-generated mask
            mask_file = os.path.splitext(self.image_files[idx])[0] + '.png'
            mask_path = os.path.join(self.mask_dir, mask_file)
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert('L')
                mask = np.array(mask) / 255.0
            else:
                # Generate mask if not found
                mask = self.mask_generator.generate_mask(image.shape[0], image.shape[1])
        else:
            # Generate mask on-the-fly
            mask = self.mask_generator.generate_mask(image.shape[0], image.shape[1])
        
        # Apply transformations
        if self.transform is not None:
            # Albumentations expects mask as additional_targets
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
            
            # Ensure mask is binary and has correct shape
            if isinstance(mask, torch.Tensor):
                mask = (mask > 0.5).float()
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)
            else:
                mask = torch.from_numpy(mask).float()
                mask = (mask > 0.5).float()
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)
        else:
            # Convert to tensors manually
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            image = (image - 0.5) / 0.5  # Normalize to [-1, 1]
            mask = torch.from_numpy(mask).unsqueeze(0).float()
        
        # Create masked image
        # mask: 1 = regions to remove, 0 = regions to keep
        masked_image = image * (1 - mask)
        
        # Invert mask for PartialConv (which expects 1=valid, 0=masked)
        mask = 1 - mask
        
        return image, mask, masked_image


class VideoInpaintingDataset(Dataset):
    """Dataset for video inpainting with temporal consistency."""
    
    def __init__(
        self,
        video_dir: str,
        mask_config: dict,
        transform: Optional[Callable] = None,
        num_frames: int = 5,
    ):
        """
        Args:
            video_dir: Directory containing video frames (organized by video)
            mask_config: Configuration for mask generation
            transform: Albumentations transform pipeline
            num_frames: Number of consecutive frames to load
        """
        self.video_dir = video_dir
        self.transform = transform
        self.num_frames = num_frames
        
        # Initialize mask generator
        self.mask_generator = MaskGenerator(**mask_config)
        
        # Get list of video directories
        self.video_dirs = [
            os.path.join(video_dir, d)
            for d in os.listdir(video_dir)
            if os.path.isdir(os.path.join(video_dir, d))
        ]
        
        # Build frame sequences
        self.sequences = []
        for vdir in self.video_dirs:
            frames = sorted([
                f for f in os.listdir(vdir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
            ])
            
            # Create overlapping sequences
            for i in range(len(frames) - num_frames + 1):
                self.sequences.append((vdir, frames[i:i+num_frames]))
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            images: Sequence of images (T, C, H, W)
            masks: Sequence of masks (T, 1, H, W)
            masked_images: Images with masked regions
        """
        vdir, frame_files = self.sequences[idx]
        
        images = []
        masks = []
        
        # Generate a consistent mask for the sequence
        first_frame_path = os.path.join(vdir, frame_files[0])
        first_frame = np.array(Image.open(first_frame_path).convert('RGB'))
        base_mask = self.mask_generator.generate_mask(first_frame.shape[0], first_frame.shape[1])
        
        for frame_file in frame_files:
            # Load frame
            frame_path = os.path.join(vdir, frame_file)
            image = Image.open(frame_path).convert('RGB')
            image = np.array(image)
            
            # Use base mask with slight variations
            mask = base_mask.copy()
            
            # Apply transformations
            if self.transform is not None:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']
                
                if isinstance(mask, torch.Tensor):
                    mask = (mask > 0.5).float()
                    if mask.dim() == 2:
                        mask = mask.unsqueeze(0)
                else:
                    mask = torch.from_numpy(mask).float()
                    mask = (mask > 0.5).float()
                    if mask.dim() == 2:
                        mask = mask.unsqueeze(0)
            else:
                image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
                image = (image - 0.5) / 0.5
                mask = torch.from_numpy(mask).unsqueeze(0).float()
            
            images.append(image)
            masks.append(mask)
        
        # Stack into sequences
        images = torch.stack(images)
        masks = torch.stack(masks)
        masked_images = images * (1 - masks)
        
        return images, masks, masked_images

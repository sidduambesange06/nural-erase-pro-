"""
Core Inpainting Inference Engine

Handles model loading, inference, and post-processing.
"""

import torch
import torch.nn as nn
import numpy as np
from enum import Enum
from typing import Tuple, Optional
from PIL import Image

from src.models.generator import Generator
from src.inference.post_process import PostProcessor


class InferenceMode(Enum):
    """Inference quality modes."""
    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"


class Inpainter:
    """
    Main inference engine for image inpainting.
    
    Supports multiple quality modes and post-processing options.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'cuda',
        mode: InferenceMode = InferenceMode.BALANCED,
        use_post_processing: bool = True
    ):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on ('cuda' or 'cpu')
            mode: Inference quality mode
            use_post_processing: Whether to apply post-processing
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.mode = mode
        self.use_post_processing = use_post_processing
        
        # Load model
        self.generator = self._load_model(checkpoint_path)
        self.generator.eval()
        
        # Initialize post-processor
        if use_post_processing:
            self.post_processor = PostProcessor()
        else:
            self.post_processor = None
        
        print(f"Inpainter initialized on {self.device} in {mode.value} mode")
    
    def _load_model(self, checkpoint_path: str) -> Generator:
        """Load generator from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Get model config from checkpoint or use defaults
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
        else:
            config = {
                'in_channels': 3,
                'out_channels': 3,
                'base_channels': 64,
                'num_levels': 4,
                'use_attention': True
            }
        
        # Create generator
        generator = Generator(**config)
        generator.load_state_dict(checkpoint['generator_state_dict'])
        generator = generator.to(self.device)
        
        return generator
    
    @torch.no_grad()
    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        return_intermediate: bool = False
    ) -> np.ndarray:
        """
        Inpaint image using mask.
        
        Args:
            image: Input image (H, W, 3) in range [0, 255]
            mask: Binary mask (H, W) where 1 = inpaint region
            return_intermediate: Whether to return intermediate results
        
        Returns:
            Inpainted image (H, W, 3) in range [0, 255]
        """
        # Preprocess
        image_tensor, mask_tensor, original_size = self._preprocess(image, mask)
        
        # Create masked image
        masked_image = image_tensor * (1 - mask_tensor)
        
        # Run inference
        if self.mode == InferenceMode.FAST:
            output = self._fast_inference(masked_image, mask_tensor)
        elif self.mode == InferenceMode.QUALITY:
            output = self._quality_inference(masked_image, mask_tensor)
        else:  # BALANCED
            output = self._balanced_inference(masked_image, mask_tensor)
        
        # Post-process
        result = self._postprocess(output, image_tensor, mask_tensor, original_size)
        
        if return_intermediate:
            return result, {
                'masked': self._tensor_to_image(masked_image, original_size),
                'raw_output': self._tensor_to_image(output, original_size)
            }
        
        return result
    
    def _preprocess(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        """Preprocess image and mask for inference."""
        original_size = image.shape[:2]
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image).float() / 255.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
        
        # Normalize to [-1, 1]
        image_tensor = (image_tensor - 0.5) / 0.5
        
        # Process mask
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask_tensor = torch.from_numpy(mask).float() / 255.0
        mask_tensor = (mask_tensor > 0.5).float()
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
        
        # Move to device
        image_tensor = image_tensor.to(self.device)
        mask_tensor = mask_tensor.to(self.device)
        
        return image_tensor, mask_tensor, original_size
    
    def _fast_inference(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """Fast inference with single pass."""
        return self.generator(masked_image, mask)
    
    def _balanced_inference(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """Balanced inference with moderate quality."""
        return self.generator(masked_image, mask)
    
    def _quality_inference(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """High quality inference with refinement."""
        # First pass
        output = self.generator(masked_image, mask)
        
        # Optional: Second refinement pass
        # Blend output with original in non-masked regions
        refined_input = output * mask + masked_image * (1 - mask)
        output = self.generator(refined_input, mask)
        
        return output
    
    def _postprocess(
        self,
        output: torch.Tensor,
        original: torch.Tensor,
        mask: torch.Tensor,
        original_size: Tuple[int, int]
    ) -> np.ndarray:
        """Post-process output tensor."""
        # Blend with original in non-masked regions
        result = output * mask + original * (1 - mask)
        
        # Convert to image
        result_image = self._tensor_to_image(result, original_size)
        
        # Apply post-processing
        if self.use_post_processing and self.post_processor:
            mask_np = mask.squeeze().cpu().numpy()
            mask_np = (mask_np * 255).astype(np.uint8)
            
            # Resize mask to match image
            if mask_np.shape != original_size:
                mask_pil = Image.fromarray(mask_np)
                mask_pil = mask_pil.resize((original_size[1], original_size[0]), Image.NEAREST)
                mask_np = np.array(mask_pil)
            
            result_image = self.post_processor.process(result_image, mask_np)
        
        return result_image
    
    def _tensor_to_image(
        self,
        tensor: torch.Tensor,
        size: Tuple[int, int]
    ) -> np.ndarray:
        """Convert tensor to numpy image."""
        # Denormalize from [-1, 1] to [0, 1]
        tensor = (tensor + 1) / 2
        tensor = torch.clamp(tensor, 0, 1)
        
        # Convert to numpy
        image = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        
        # Resize if needed
        if image.shape[:2] != size:
            image_pil = Image.fromarray(image)
            image_pil = image_pil.resize((size[1], size[0]), Image.LANCZOS)
            image = np.array(image_pil)
        
        return image
    
    def inpaint_batch(
        self,
        images: list,
        masks: list
    ) -> list:
        """
        Inpaint multiple images.
        
        Args:
            images: List of images (H, W, 3)
            masks: List of masks (H, W)
        
        Returns:
            List of inpainted images
        """
        results = []
        for image, mask in zip(images, masks):
            result = self.inpaint(image, mask)
            results.append(result)
        return results
    
    def set_mode(self, mode: InferenceMode):
        """Change inference mode."""
        self.mode = mode
        print(f"Inference mode changed to: {mode.value}")
    
    def enable_post_processing(self, enable: bool = True):
        """Enable or disable post-processing."""
        self.use_post_processing = enable
        if enable and self.post_processor is None:
            self.post_processor = PostProcessor()
        print(f"Post-processing: {'enabled' if enable else 'disabled'}")

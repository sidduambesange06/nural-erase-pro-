"""
Inference Script for NeuralErase Pro

Performs inpainting on single images or batches.
"""

import argparse
import yaml
import torch
import os
import sys
import numpy as np
from PIL import Image
import cv2

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.generator import Generator


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_image(image_path: str, size: int = 256) -> torch.Tensor:
    """Load and preprocess image."""
    image = Image.open(image_path).convert('RGB')
    image = image.resize((size, size), Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5  # Normalize to [-1, 1]
    image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    return image


def load_mask(mask_path: str, size: int = 256) -> torch.Tensor:
    """Load and preprocess mask."""
    mask = Image.open(mask_path).convert('L')
    mask = mask.resize((size, size), Image.NEAREST)
    mask = np.array(mask).astype(np.float32) / 255.0
    mask = (mask > 0.5).astype(np.float32)  # Binarize
    mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
    return mask


def save_image(tensor: torch.Tensor, output_path: str):
    """Save tensor as image."""
    # Denormalize from [-1, 1] to [0, 1]
    tensor = (tensor + 1) / 2
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy
    image = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    image = (image * 255).astype(np.uint8)
    
    # Save
    Image.fromarray(image).save(output_path)


def main():
    parser = argparse.ArgumentParser(description='Run inference with NeuralErase Pro')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--mask', type=str, required=True,
                        help='Path to mask image (white = remove)')
    parser.add_argument('--output', type=str, default='output.png',
                        help='Path to save output image')
    parser.add_argument('--model-config', type=str, default='config/model_config.yaml',
                        help='Path to model configuration file')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--size', type=int, default=256,
                        help='Image size for processing')
    parser.add_argument('--save-comparison', action='store_true',
                        help='Save side-by-side comparison')
    
    args = parser.parse_args()
    
    # Load model configuration
    model_config = load_config(args.model_config)
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create generator
    print("Creating generator...")
    generator = Generator(
        in_channels=model_config['generator']['in_channels'],
        out_channels=model_config['generator']['out_channels'],
        base_channels=model_config['generator']['base_channels'],
        num_levels=model_config['generator']['num_levels'],
        use_attention=model_config['generator']['use_attention']
    )
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator = generator.to(device)
    generator.eval()
    
    # Load image and mask
    print(f"Loading image: {args.image}")
    image = load_image(args.image, args.size).to(device)
    
    print(f"Loading mask: {args.mask}")
    mask = load_mask(args.mask, args.size).to(device)
    
    # Create masked image
    masked_image = image * (1 - mask)
    
    # Run inference
    print("Running inference...")
    with torch.no_grad():
        output = generator(masked_image, mask)
    
    # Save output
    print(f"Saving output to: {args.output}")
    save_image(output, args.output)
    
    # Save comparison if requested
    if args.save_comparison:
        comparison_path = args.output.replace('.png', '_comparison.png')
        print(f"Saving comparison to: {comparison_path}")
        
        # Create side-by-side comparison
        input_img = (image + 1) / 2
        masked_img = (masked_image + 1) / 2
        output_img = (output + 1) / 2
        
        comparison = torch.cat([input_img, masked_img, output_img], dim=3)
        save_image(comparison * 2 - 1, comparison_path)
    
    print("Done!")


if __name__ == '__main__':
    main()

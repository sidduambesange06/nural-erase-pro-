"""
Evaluation Script for NeuralErase Pro

Evaluates trained model on test set and computes metrics.
"""

import argparse
import yaml
import torch
import os
import sys
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.generator import Generator
from src.models.feature_extractor import PerceptualFeatureExtractor
from src.data.dataloader import create_dataloaders
from src.training.metrics import MetricsCalculator


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Evaluate NeuralErase Pro model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config/train_config.yaml',
                        help='Path to training configuration file')
    parser.add_argument('--model-config', type=str, default='config/model_config.yaml',
                        help='Path to model configuration file')
    parser.add_argument('--test-dir', type=str, default='data/raw/images',
                        help='Directory containing test images')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size for evaluation')
    
    args = parser.parse_args()
    
    # Load configurations
    train_config = load_config(args.config)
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
    
    # Create feature extractor for metrics
    feature_extractor = PerceptualFeatureExtractor(
        in_channels=model_config['feature_extractor']['in_channels']
    )
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    # Create metrics calculator
    metrics_calculator = MetricsCalculator(feature_extractor)
    
    # Create test dataloader
    print("Creating test dataloader...")
    from src.data.dataset import InpaintingDataset
    from src.data.augmentations import get_augmentation_pipeline
    
    test_transform = get_augmentation_pipeline(
        image_size=train_config['data']['image_size'],
        is_training=False
    )
    
    test_dataset = InpaintingDataset(
        image_dir=args.test_dir,
        mask_config=train_config['data']['mask_config'],
        transform=test_transform
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=train_config['data']['num_workers'],
        pin_memory=True
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate
    print("\nEvaluating...")
    all_metrics = {
        'psnr': [],
        'ssim': [],
        'l1': [],
    }
    
    with torch.no_grad():
        for images, masks, masked_images in tqdm(test_loader):
            images = images.to(device)
            masks = masks.to(device)
            masked_images = masked_images.to(device)
            
            # Generate predictions
            pred_images = generator(masked_images, masks)
            
            # Compute metrics
            batch_metrics = metrics_calculator.compute_all_metrics(
                pred_images, images, masks
            )
            
            for key in batch_metrics:
                if key in all_metrics:
                    all_metrics[key].append(batch_metrics[key])
            
            # Compute L1 loss
            l1_loss = torch.abs(pred_images - images).mean()
            all_metrics['l1'].append(l1_loss.item())
    
    # Compute average metrics
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    for key in all_metrics:
        values = all_metrics[key]
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"{key.upper()}: {mean_val:.4f} ± {std_val:.4f}")
    print("="*50)


if __name__ == '__main__':
    main()

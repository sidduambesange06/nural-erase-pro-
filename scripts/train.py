"""
Training Script for NeuralErase Pro

Main entry point for training the inpainting model.
"""

import argparse
import yaml
import torch
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.generator import Generator
from src.models.discriminator import GlobalDiscriminator, LocalDiscriminator
from src.models.feature_extractor import PerceptualFeatureExtractor
from src.data.dataloader import create_dataloaders
from src.training.trainer import InpaintingTrainer


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Train NeuralErase Pro inpainting model')
    parser.add_argument('--config', type=str, default='config/train_config.yaml',
                        help='Path to training configuration file')
    parser.add_argument('--model-config', type=str, default='config/model_config.yaml',
                        help='Path to model configuration file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Load configurations
    train_config = load_config(args.config)
    model_config = load_config(args.model_config)
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create models
    print("Creating models...")
    generator = Generator(
        in_channels=model_config['generator']['in_channels'],
        out_channels=model_config['generator']['out_channels'],
        encoder_channels=model_config['generator']['encoder_channels'],
        use_attention=model_config['generator']['use_attention_gates']
    )
    
    global_discriminator = GlobalDiscriminator(
        in_channels=model_config['global_discriminator']['in_channels'],
        channels=model_config['global_discriminator']['channels'],
        use_spectral_norm=model_config['global_discriminator']['use_spectral_norm']
    )
    
    # Create local discriminator if enabled
    local_discriminator = None
    if train_config['training'].get('use_local_discriminator', True):
        local_discriminator = LocalDiscriminator(
            in_channels=model_config['local_discriminator']['in_channels'],
            channels=model_config['local_discriminator']['channels'],
            use_spectral_norm=model_config['local_discriminator']['use_spectral_norm']
        )
    
    feature_extractor = PerceptualFeatureExtractor()
    
    # Print model sizes
    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in global_discriminator.parameters())
    print(f"Generator parameters: {g_params:,}")
    print(f"Global Discriminator parameters: {d_params:,}")
    if local_discriminator:
        ld_params = sum(p.numel() for p in local_discriminator.parameters())
        print(f"Local Discriminator parameters: {ld_params:,}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_image_dir=train_config['data']['train_dir'],
        val_image_dir=train_config['data']['val_dir'],
        mask_config=train_config['data']['mask_config'],
        batch_size=train_config['training']['batch_size'],
        num_workers=train_config['data']['num_workers'],
        image_size=train_config['data']['image_size'],
        augmentation_prob=train_config['data']['augmentation_prob']
    )
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create trainer
    print("Creating trainer...")
    trainer = InpaintingTrainer(
        generator=generator,
        global_discriminator=global_discriminator,
        local_discriminator=local_discriminator,
        feature_extractor=feature_extractor,
        loss_config=train_config['loss'],
        optimizer_config=train_config['optimizer'],
        device=device,
        checkpoint_dir=train_config['training']['checkpoint_dir'],
        log_dir=train_config['training']['log_dir'],
        use_mixed_precision=train_config['training']['use_mixed_precision'],
        gradient_accumulation_steps=train_config['training']['gradient_accumulation_steps']
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    print("\nStarting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=train_config['training']['num_epochs'],
        save_interval=train_config['training']['save_interval'],
        val_interval=train_config['training']['val_interval']
    )


if __name__ == '__main__':
    main()

"""
Quick training test to verify the system works
"""

import torch
import yaml
from pathlib import Path
from src.models.generator import PartialConvUNet
from src.models.discriminator import GlobalDiscriminator, LocalDiscriminator
from src.data.dataset import InpaintingDataset
from src.data.augmentations import get_augmentation_pipeline
from torch.utils.data import DataLoader

def test_training_setup():
    """Test that training components are working."""
    print("=" * 60)
    print("NEURALERASE PRO - TRAINING SETUP TEST")
    print("=" * 60)
    
    # Load config
    with open('config/train_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("\n✓ Configuration loaded")
    
    # Check dataset
    train_dir = Path(config['data']['train_dir'])
    mask_dir = Path(config['data']['mask_dir']) / 'train'
    
    if not train_dir.exists():
        print(f"✗ Training directory not found: {train_dir}")
        return False
    
    if not mask_dir.exists():
        print(f"✗ Mask directory not found: {mask_dir}")
        return False
    
    train_images = list(train_dir.glob('*.tif'))
    mask_images = list(mask_dir.glob('*.tif'))
    
    print(f"✓ Found {len(train_images)} training images")
    print(f"✓ Found {len(mask_images)} training masks")
    
    # Test dataset loading
    print("\n" + "=" * 60)
    print("TESTING DATASET LOADING")
    print("=" * 60)
    
    try:
        # Create transform pipeline
        transform = get_augmentation_pipeline(
            image_size=config['data']['image_size'],
            is_training=False,  # Use validation transforms for testing
            augmentation_prob=0.0
        )
        
        dataset = InpaintingDataset(
            image_dir=str(train_dir),
            mask_config=config['data']['mask_config'],
            mask_dir=str(mask_dir),
            transform=transform
        )
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Test loading one sample
        image, mask, masked_image = dataset[0]
        print(f"✓ Sample loaded:")
        print(f"  - Image shape: {image.shape}")
        print(f"  - Mask shape: {mask.shape}")
        print(f"  - Masked image shape: {masked_image.shape}")
        
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        return False
    
    # Test dataloader
    try:
        dataloader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0  # Use 0 for testing
        )
        images, masks, masked_images = next(iter(dataloader))
        print(f"✓ DataLoader working:")
        print(f"  - Batch image shape: {images.shape}")
        print(f"  - Batch mask shape: {masks.shape}")
        print(f"  - Batch masked image shape: {masked_images.shape}")
    except Exception as e:
        print(f"✗ DataLoader failed: {e}")
        return False
    
    # Test model creation
    print("\n" + "=" * 60)
    print("TESTING MODEL CREATION")
    print("=" * 60)
    
    try:
        # Load model config
        with open('config/model_config.yaml', 'r') as f:
            model_config = yaml.safe_load(f)
        
        # Create generator
        generator = PartialConvUNet(
            in_channels=model_config['generator']['in_channels'],
            out_channels=model_config['generator']['out_channels'],
            encoder_channels=model_config['generator']['encoder_channels'],
            use_attention=model_config['generator']['use_attention_gates']
        )
        print(f"✓ Generator (PartialConvUNet) created")
        print(f"  - Parameters: {sum(p.numel() for p in generator.parameters()):,}")
        
        # Create discriminators
        global_disc = GlobalDiscriminator(
            in_channels=model_config['global_discriminator']['in_channels'],
            channels=model_config['global_discriminator']['channels'],
            use_spectral_norm=model_config['global_discriminator']['use_spectral_norm']
        )
        print(f"✓ Global Discriminator created")
        print(f"  - Parameters: {sum(p.numel() for p in global_disc.parameters()):,}")
        
        local_disc = LocalDiscriminator(
            in_channels=model_config['local_discriminator']['in_channels'],
            channels=model_config['local_discriminator']['channels'],
            use_spectral_norm=model_config['local_discriminator']['use_spectral_norm']
        )
        print(f"✓ Local Discriminator created")
        print(f"  - Parameters: {sum(p.numel() for p in local_disc.parameters()):,}")
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test forward pass
    print("\n" + "=" * 60)
    print("TESTING FORWARD PASS")
    print("=" * 60)
    
    try:
        # Get a batch
        images, masks, masked_images = next(iter(dataloader))
        
        print(f"Input shape: {masked_images.shape}")
        
        # Forward pass through generator
        with torch.no_grad():
            output, features = generator(masked_images, masks)
        
        print(f"✓ Generator forward pass successful")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Features: {len(features)} feature maps")
        
        # Forward pass through discriminators
        with torch.no_grad():
            global_out = global_disc(output)
            local_out = local_disc(output)
        
        print(f"✓ Discriminator forward pass successful")
        print(f"  - Global output shape: {global_out.shape}")
        print(f"  - Local output shape: {local_out.shape}")
        
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)
    print("\nYour system is ready for training!")
    print("\nTo start training, run:")
    print("  python scripts/train.py --config config/train_config.yaml")
    print("\nNote: Training on CPU will be slow. Consider using GPU for faster training.")
    
    return True

if __name__ == "__main__":
    success = test_training_setup()
    exit(0 if success else 1)

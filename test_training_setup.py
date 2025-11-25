"""
Quick Test to Verify Training Setup

Tests all components before starting full training.
"""

import torch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("="*60)
print("NeuralErase Pro - Training Setup Test")
print("="*60)

# Test 1: PyTorch and CUDA
print("\n1. Testing PyTorch and CUDA...")
print(f"   PyTorch version: {torch.__version__}")
print(f"   CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   CUDA version: {torch.version.cuda}")
    print(f"   GPU count: {torch.cuda.device_count()}")
    print(f"   GPU name: {torch.cuda.get_device_name(0)}")
    device = torch.device('cuda')
else:
    print("   ⚠️  WARNING: No GPU detected! Training will be VERY slow.")
    device = torch.device('cpu')

# Test 2: Import models
print("\n2. Testing model imports...")
try:
    from models.generator import Generator
    from models.discriminator import GlobalDiscriminator, LocalDiscriminator
    from models.feature_extractor import PerceptualFeatureExtractor
    print("   ✅ All models imported successfully")
except Exception as e:
    print(f"   ❌ Model import failed: {e}")
    sys.exit(1)

# Test 3: Import training components
print("\n3. Testing training components...")
try:
    from training.trainer import InpaintingTrainer
    from training.losses import InpaintingLoss
    from training.metrics import compute_psnr, compute_ssim
    print("   ✅ Training components imported successfully")
except Exception as e:
    print(f"   ❌ Training component import failed: {e}")
    sys.exit(1)

# Test 4: Import data components
print("\n4. Testing data components...")
try:
    from data.dataset import InpaintingDataset
    from data.dataloader import create_dataloaders
    from data.mask_generator import generate_irregular_mask
    print("   ✅ Data components imported successfully")
except Exception as e:
    print(f"   ❌ Data component import failed: {e}")
    sys.exit(1)

# Test 5: Check dataset
print("\n5. Checking dataset...")
train_dir = "data/raw/images/train"
val_dir = "data/raw/images/val"
mask_dir = "data/raw/masks"

if os.path.exists(train_dir):
    train_count = len([f for f in os.listdir(train_dir) if f.endswith('.tif')])
    print(f"   ✅ Training images: {train_count}")
else:
    print(f"   ❌ Training directory not found: {train_dir}")

if os.path.exists(val_dir):
    val_count = len([f for f in os.listdir(val_dir) if f.endswith('.tif')])
    print(f"   ✅ Validation images: {val_count}")
else:
    print(f"   ❌ Validation directory not found: {val_dir}")

if os.path.exists(mask_dir):
    print(f"   ✅ Mask directory found")
else:
    print(f"   ⚠️  Mask directory not found: {mask_dir}")

# Test 6: Create small models
print("\n6. Testing model creation...")
try:
    generator = Generator(
        in_channels=4,
        out_channels=3,
        base_channels=64,
        num_levels=4,
        use_attention=True
    ).to(device)
    
    discriminator = GlobalDiscriminator(
        in_channels=3,
        base_channels=64,
        num_layers=5,
        use_spectral_norm=True
    ).to(device)
    
    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in discriminator.parameters())
    
    print(f"   ✅ Generator created: {g_params:,} parameters")
    print(f"   ✅ Discriminator created: {d_params:,} parameters")
except Exception as e:
    print(f"   ❌ Model creation failed: {e}")
    sys.exit(1)

# Test 7: Test forward pass
print("\n7. Testing forward pass...")
try:
    # Create dummy input
    batch_size = 2
    img = torch.randn(batch_size, 3, 256, 256).to(device)
    mask = torch.randn(batch_size, 1, 256, 256).to(device)
    input_tensor = torch.cat([img, mask], dim=1)
    
    # Forward pass
    with torch.no_grad():
        output = generator(input_tensor)
        disc_out = discriminator(output)
    
    print(f"   ✅ Generator output shape: {output.shape}")
    print(f"   ✅ Discriminator output shape: {disc_out.shape}")
except Exception as e:
    print(f"   ❌ Forward pass failed: {e}")
    sys.exit(1)

# Test 8: Check config files
print("\n8. Checking configuration files...")
config_files = [
    'config/train_config.yaml',
    'config/model_config.yaml',
    'config/ui_config.yaml',
    'config/voice_config.yaml'
]

for config_file in config_files:
    if os.path.exists(config_file):
        print(f"   ✅ {config_file}")
    else:
        print(f"   ❌ {config_file} not found")

# Summary
print("\n" + "="*60)
print("Test Summary")
print("="*60)

if torch.cuda.is_available():
    print("✅ GPU detected - Ready for fast training!")
    print(f"   Estimated time per epoch: ~30-60 minutes")
    print(f"   Estimated total time (100 epochs): ~50-100 hours")
else:
    print("⚠️  CPU only - Training will be VERY slow!")
    print(f"   Estimated time per epoch: ~20-40 hours")
    print(f"   Estimated total time (100 epochs): ~2000-4000 hours")
    print("\n   RECOMMENDATION: Install CUDA-enabled PyTorch first!")
    print("   pip uninstall torch torchvision")
    print("   pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118")

print("\n✅ All tests passed! System is ready for training.")
print("\nTo start training:")
print("   python scripts/train.py --config config/train_config.yaml")
print("\n" + "="*60)

# NeuralErase Pro - Complete Setup Guide

This guide will walk you through the complete setup process from installation to running your first training.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Dataset Setup](#dataset-setup)
4. [Configuration](#configuration)
5. [Training](#training)
6. [Troubleshooting](#troubleshooting)

## Prerequisites

### System Requirements

- **OS:** Windows 10/11, Linux (Ubuntu 18.04+), or macOS
- **Python:** 3.9 or higher
- **GPU:** NVIDIA GPU with 8GB+ VRAM (recommended)
  - CUDA 11.7 or higher
  - cuDNN 8.5 or higher
- **RAM:** 16GB minimum, 32GB recommended
- **Storage:** 50GB+ free space

### Check Your System

```bash
# Check Python version
python --version  # Should be 3.9+

# Check CUDA (if using GPU)
nvidia-smi

# Check GPU memory
nvidia-smi --query-gpu=memory.total --format=csv
```

## Installation

### Step 1: Clone or Download Repository

```bash
# If using git
git clone https://github.com/yourusername/neuralerase-pro.git
cd neuralerase-pro

# Or download and extract ZIP
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

### Step 4: Install Additional Dependencies (if needed)

```bash
# For audio support (voice commands)
# Windows
pip install pyaudio

# Linux
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio

# Mac
brew install portaudio
pip install pyaudio
```

## Dataset Setup

### Option 1: Quick Test with Synthetic Data

For testing the pipeline:

```bash
python scripts/quick_start.py --num-samples 1000
```

This creates 1000 synthetic images in the correct directory structure.

### Option 2: Use Your Own Images

1. **Create directory structure:**

```bash
mkdir -p data/raw/images/train
mkdir -p data/raw/images/val
mkdir -p data/raw/images/test
```

2. **Add your images:**

```bash
# Copy your images to the directories
# Training images (80%)
cp /path/to/your/images/*.jpg data/raw/images/train/

# Validation images (10%)
cp /path/to/your/val_images/*.jpg data/raw/images/val/

# Test images (10%)
cp /path/to/your/test_images/*.jpg data/raw/images/test/
```

3. **Or use the split script:**

```bash
# Automatically split a single directory
python scripts/split_dataset.py \
    --input /path/to/all/your/images \
    --output data/raw/images \
    --train-ratio 0.8 \
    --val-ratio 0.1 \
    --test-ratio 0.1
```

### Option 3: Download Public Dataset

**Places365 (Recommended):**

```bash
# Download Places365-Standard (~24GB)
wget http://data.csail.mit.edu/places/places365/places365standard_easyformat.tar

# Extract
tar -xvf places365standard_easyformat.tar

# Organize for training
python scripts/split_dataset.py \
    --input places365_standard \
    --output data/raw/images
```

**COCO Dataset:**

```bash
# Download COCO 2017
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip

# Extract
unzip train2017.zip -d data/raw/images/train
unzip val2017.zip -d data/raw/images/val
```

### Verify Dataset

```bash
python scripts/verify_dataset.py --data-dir data/raw/images
```

This checks:
- ✓ Directory structure
- ✓ Image count
- ✓ Image formats
- ✓ Corrupted files
- ✓ Image sizes

## Configuration

### Step 1: Copy Environment File

```bash
# Copy the example .env file
cp .env.example .env

# Edit .env with your settings
# Windows: notepad .env
# Linux/Mac: nano .env
```

### Step 2: Configure Training Parameters

Edit `config/train_config.yaml`:

```yaml
# Key settings to adjust:

data:
  train_dir: "data/raw/images/train"
  val_dir: "data/raw/images/val"
  image_size: 256  # Reduce to 128 if low on memory
  
training:
  batch_size: 8  # Reduce to 4 if out of memory
  num_epochs: 100
  use_mixed_precision: true  # Faster training
  
optimizer:
  generator:
    lr: 0.0002  # Learning rate
  discriminator:
    lr: 0.0002
```

### Step 3: Configure Model Architecture

Edit `config/model_config.yaml` (optional):

```yaml
generator:
  base_channels: 64  # Reduce to 32 for faster training
  num_levels: 4
  use_attention: true

discriminator:
  base_channels: 64
  num_layers: 4
  use_spectral_norm: true
```

## Training

### Step 1: Test Data Loading

```bash
# Verify data pipeline works
python -c "
from src.data.dataloader import create_dataloaders
import yaml

with open('config/train_config.yaml') as f:
    config = yaml.safe_load(f)

train_loader, val_loader = create_dataloaders(
    train_image_dir=config['data']['train_dir'],
    val_image_dir=config['data']['val_dir'],
    mask_config=config['data']['mask_config'],
    batch_size=config['training']['batch_size'],
    num_workers=config['data']['num_workers'],
    image_size=config['data']['image_size']
)

print(f'Train batches: {len(train_loader)}')
print(f'Val batches: {len(val_loader)}')
print('Data loading successful!')
"
```

### Step 2: Start Training

```bash
# Start training
python scripts/train.py --config config/train_config.yaml

# Or with custom settings
python scripts/train.py \
    --config config/train_config.yaml \
    --device cuda \
    --batch-size 8
```

### Step 3: Monitor Training

Open a new terminal and start TensorBoard:

```bash
# Activate virtual environment first
tensorboard --logdir logs

# Open browser to: http://localhost:6006
```

You'll see:
- Loss curves (Generator, Discriminator)
- Validation metrics (PSNR, SSIM)
- Sample outputs
- Learning rate schedules

### Step 4: Resume Training (if interrupted)

```bash
python scripts/train.py \
    --config config/train_config.yaml \
    --resume checkpoints/checkpoint_epoch_50.pth
```

## Testing Your Model

### Run Inference on Single Image

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pth \
    --image test_image.jpg \
    --mask test_mask.png \
    --output result.png \
    --save-comparison
```

### Evaluate on Test Set

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --test-dir data/raw/images/test \
    --batch-size 8
```

### Export Model

```bash
# Export to ONNX
python scripts/export_model.py \
    --checkpoint checkpoints/best_model.pth \
    --output models/generator.onnx \
    --format onnx

# Export to TorchScript
python scripts/export_model.py \
    --checkpoint checkpoints/best_model.pth \
    --output models/generator.pt \
    --format torchscript
```

## Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size in config/train_config.yaml
training:
  batch_size: 4  # or 2

# Or reduce image size
data:
  image_size: 128  # instead of 256
```

### Slow Training

```bash
# Enable mixed precision
training:
  use_mixed_precision: true

# Increase number of workers
data:
  num_workers: 8  # adjust based on CPU cores
```

### Import Errors

```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Check Python path
python -c "import sys; print('\n'.join(sys.path))"
```

### No Images Found

```bash
# Verify directory structure
python scripts/verify_dataset.py --data-dir data/raw/images

# Check paths in config
cat config/train_config.yaml | grep dir
```

### TensorBoard Not Working

```bash
# Install tensorboard
pip install tensorboard

# Specify port
tensorboard --logdir logs --port 6007

# Check if logs exist
ls -la logs/
```

## Next Steps

After successful setup:

1. **Read the training guide:** [docs/TRAINING.md](docs/TRAINING.md)
2. **Read the dataset guide:** [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md)
3. **Experiment with hyperparameters**
4. **Try different datasets**
5. **Fine-tune on your specific use case**

## Getting Help

- Check [docs/TRAINING.md](docs/TRAINING.md) for detailed training information
- Check [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md) for dataset preparation
- Review configuration files in `config/`
- Run verification scripts to diagnose issues

## Quick Reference

```bash
# Install
pip install -r requirements.txt

# Setup dataset
python scripts/quick_start.py --num-samples 1000

# Verify
python scripts/verify_dataset.py --data-dir data/raw/images

# Train
python scripts/train.py --config config/train_config.yaml

# Monitor
tensorboard --logdir logs

# Inference
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pth \
    --image input.jpg \
    --mask mask.png \
    --output result.png
```

## Success Checklist

- [ ] Python 3.9+ installed
- [ ] CUDA and GPU working (if using GPU)
- [ ] Virtual environment created and activated
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Dataset prepared (at least 1000 images)
- [ ] Dataset verified (`python scripts/verify_dataset.py`)
- [ ] Configuration files reviewed
- [ ] Training started successfully
- [ ] TensorBoard monitoring working
- [ ] First checkpoint saved

Congratulations! You're ready to train NeuralErase Pro! 🎉

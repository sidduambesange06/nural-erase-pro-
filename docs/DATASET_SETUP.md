# Dataset Setup Guide for NeuralErase Pro

This guide explains how to prepare your dataset for training the image inpainting model.

## Directory Structure

The training pipeline expects the following directory structure:

```
data/
├── raw/
│   └── images/
│       ├── train/          # Training images
│       │   ├── image_001.jpg
│       │   ├── image_002.jpg
│       │   └── ...
│       ├── val/            # Validation images
│       │   ├── image_001.jpg
│       │   └── ...
│       └── test/           # Test images (optional)
│           ├── image_001.jpg
│           └── ...
├── processed/              # Preprocessed data (auto-generated)
└── annotations/            # Optional annotations
```

## Quick Setup

### Option 1: Use Provided Script

Run the quick start script to generate synthetic test data:

```bash
python scripts/quick_start.py --num-samples 1000
```

This creates 1000 synthetic images for testing the pipeline.

### Option 2: Use Your Own Dataset

1. **Create directories:**
```bash
mkdir -p data/raw/images/train
mkdir -p data/raw/images/val
mkdir -p data/raw/images/test
```

2. **Copy your images:**
```bash
# Copy training images
cp /path/to/your/images/*.jpg data/raw/images/train/

# Copy validation images (10-20% of total)
cp /path/to/your/val_images/*.jpg data/raw/images/val/

# Copy test images (optional)
cp /path/to/your/test_images/*.jpg data/raw/images/test/
```

## Recommended Datasets

### 1. Places365-Standard (Recommended)

**Size:** ~1.8M images, 365 scene categories  
**Download:** http://places2.csail.mit.edu/download.html

```bash
# Download and extract
wget http://data.csail.mit.edu/places/places365/places365standard_easyformat.tar
tar -xvf places365standard_easyformat.tar

# Organize for training
python scripts/prepare_places365.py --input places365_standard --output data/raw/images
```

### 2. ImageNet

**Size:** 1.2M images, 1000 classes  
**Download:** https://www.image-net.org/download.php

```bash
# After downloading ImageNet
python scripts/prepare_imagenet.py --input /path/to/imagenet --output data/raw/images
```

### 3. COCO Dataset

**Size:** 330K images  
**Download:** https://cocodataset.org/#download

```bash
# Download COCO 2017
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip

unzip train2017.zip -d data/raw/images/train
unzip val2017.zip -d data/raw/images/val
```

### 4. CelebA-HQ (For Faces)

**Size:** 30K high-quality face images  
**Download:** https://github.com/tkarras/progressive_growing_of_gans

```bash
# After downloading
python scripts/prepare_celebahq.py --input /path/to/celebahq --output data/raw/images
```

### 5. Custom Dataset

For your own images:
- Minimum 1000 images recommended
- Minimum 10,000 images for production quality
- Images should be diverse in content
- Resolution: 256x256 or higher (will be resized)

## Dataset Preparation Scripts

### Create Dataset Split Script

```bash
# Create train/val/test split from a single directory
python scripts/split_dataset.py \
    --input /path/to/all/images \
    --output data/raw/images \
    --train-ratio 0.8 \
    --val-ratio 0.1 \
    --test-ratio 0.1
```

### Download Places365 Script

Create `scripts/prepare_places365.py`:

```python
import os
import shutil
from pathlib import Path
import argparse

def prepare_places365(input_dir, output_dir, max_images=None):
    """Prepare Places365 dataset for training."""
    
    # Create output directories
    train_dir = Path(output_dir) / 'train'
    val_dir = Path(output_dir) / 'val'
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Process training images
    train_input = Path(input_dir) / 'train'
    count = 0
    
    for category_dir in train_input.iterdir():
        if category_dir.is_dir():
            for img_file in category_dir.glob('*.jpg'):
                if max_images and count >= max_images:
                    break
                shutil.copy(img_file, train_dir / f'{count:06d}.jpg')
                count += 1
    
    print(f"Copied {count} training images")
    
    # Process validation images
    val_input = Path(input_dir) / 'val'
    count = 0
    
    for img_file in val_input.glob('*.jpg'):
        if max_images and count >= max_images // 10:
            break
        shutil.copy(img_file, val_dir / f'{count:06d}.jpg')
        count += 1
    
    print(f"Copied {count} validation images")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-images', type=int, default=None)
    args = parser.parse_args()
    
    prepare_places365(args.input, args.output, args.max_images)
```

### Split Dataset Script

Create `scripts/split_dataset.py`:

```python
import os
import shutil
from pathlib import Path
import argparse
import random

def split_dataset(input_dir, output_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """Split images into train/val/test sets."""
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    all_images = [
        f for f in Path(input_dir).iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    # Shuffle
    random.shuffle(all_images)
    
    # Calculate splits
    total = len(all_images)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    
    train_images = all_images[:train_count]
    val_images = all_images[train_count:train_count + val_count]
    test_images = all_images[train_count + val_count:]
    
    # Create output directories
    train_dir = Path(output_dir) / 'train'
    val_dir = Path(output_dir) / 'val'
    test_dir = Path(output_dir) / 'test'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy files
    print(f"Copying {len(train_images)} training images...")
    for i, img in enumerate(train_images):
        shutil.copy(img, train_dir / f'{i:06d}{img.suffix}')
    
    print(f"Copying {len(val_images)} validation images...")
    for i, img in enumerate(val_images):
        shutil.copy(img, val_dir / f'{i:06d}{img.suffix}')
    
    print(f"Copying {len(test_images)} test images...")
    for i, img in enumerate(test_images):
        shutil.copy(img, test_dir / f'{i:06d}{img.suffix}')
    
    print(f"\nDataset split complete!")
    print(f"Train: {len(train_images)}")
    print(f"Val: {len(val_images)}")
    print(f"Test: {len(test_images)}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input directory with all images')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--test-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    split_dataset(args.input, args.output, args.train_ratio, args.val_ratio, args.test_ratio)
```

## Image Requirements

### Format
- Supported formats: JPG, JPEG, PNG, BMP
- Recommended: JPG for storage efficiency

### Resolution
- Minimum: 256x256 pixels
- Recommended: 512x512 or higher
- Images will be automatically resized during training

### Quality
- Avoid heavily compressed images
- Avoid images with watermarks
- Diverse content improves model generalization

### Quantity
- **Minimum for testing:** 100 images
- **Minimum for training:** 1,000 images
- **Recommended:** 10,000+ images
- **Production quality:** 100,000+ images

## Validation Split

The validation set should:
- Be 10-20% of total dataset
- Represent the same distribution as training data
- Never be used for training
- Be used to monitor overfitting

## Data Augmentation

The training pipeline automatically applies:
- Random crops and resizing
- Horizontal flips
- Color jittering
- Rotation (±15°)
- Gaussian noise and blur

Configure in `config/train_config.yaml`:

```yaml
data:
  augmentation_prob: 0.8  # Probability of applying augmentations
```

## Mask Generation

Masks are generated automatically during training. No need to provide masks!

The mask generator creates irregular masks with:
- Random brush strokes
- Variable sizes (20-40% of image)
- Irregular shapes

Configure in `config/train_config.yaml`:

```yaml
mask_config:
  mask_type: "irregular"
  max_vertex: 12
  max_length: 100
  max_brush_width: 40
  min_num_strokes: 1
  max_num_strokes: 5
  mask_ratio_range: [0.2, 0.4]
```

## Verify Dataset

After setting up your dataset, verify it:

```bash
python scripts/verify_dataset.py --data-dir data/raw/images
```

This checks:
- Directory structure
- Image count
- Image formats
- Image sizes
- Corrupted files

## Troubleshooting

### Issue: "No images found"
- Check directory structure matches expected format
- Verify image file extensions (.jpg, .png, etc.)
- Check file permissions

### Issue: "Out of memory"
- Reduce batch size in config
- Reduce image size
- Use fewer workers

### Issue: "Corrupted images"
- Run verification script to identify bad files
- Remove or replace corrupted images

## Next Steps

After dataset setup:

1. **Verify installation:**
```bash
pip install -r requirements.txt
```

2. **Test data loading:**
```bash
python scripts/test_dataloader.py
```

3. **Start training:**
```bash
python scripts/train.py --config config/train_config.yaml
```

4. **Monitor training:**
```bash
tensorboard --logdir logs
```

## Additional Resources

- [Training Guide](TRAINING.md)
- [Model Configuration](../config/train_config.yaml)
- [Quick Start](../scripts/quick_start.py)

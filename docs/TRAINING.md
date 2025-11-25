# Training Guide for NeuralErase Pro

This guide covers training the image inpainting model from scratch.

## Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended: 8GB+ VRAM)
- Training dataset of images

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare your dataset:
```
data/
├── raw/
│   └── images/
│       ├── train/
│       │   ├── image1.jpg
│       │   ├── image2.jpg
│       │   └── ...
│       └── val/
│           ├── image1.jpg
│           └── ...
```

## Configuration

Edit `config/train_config.yaml` to customize training parameters:

### Key Parameters

- **batch_size**: Number of images per batch (default: 8)
- **num_epochs**: Total training epochs (default: 100)
- **image_size**: Input image resolution (default: 256)
- **use_mixed_precision**: Enable FP16 training for speed (default: true)

### Loss Weights

Adjust loss component weights in the config:

```yaml
loss:
  l1_weight: 1.0          # Pixel-wise reconstruction
  ssim_weight: 1.0        # Structural similarity
  perceptual_weight: 0.1  # Perceptual quality
  style_weight: 120.0     # Style consistency
  tv_weight: 0.1          # Smoothness
  gan_weight: 0.1         # Adversarial realism
```

### Mask Generation

Configure irregular mask generation:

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

## Training

### Start Training

```bash
python scripts/train.py --config config/train_config.yaml
```

### Resume from Checkpoint

```bash
python scripts/train.py --resume checkpoints/checkpoint_epoch_50.pth
```

### Multi-GPU Training

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/train.py --config config/train_config.yaml
```

## Monitoring

### TensorBoard

Monitor training progress in real-time:

```bash
tensorboard --logdir logs
```

View metrics:
- Generator losses (L1, SSIM, Perceptual, Style, TV, GAN)
- Discriminator losses (Real, Fake)
- Validation metrics (PSNR, SSIM)

### Checkpoints

Checkpoints are saved to `checkpoints/` directory:
- `checkpoint_epoch_N.pth`: Regular checkpoints every N epochs
- `best_model.pth`: Best model based on validation SSIM
- Top 3 checkpoints are kept automatically

## Evaluation

Evaluate a trained model on test set:

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pth \
    --test-dir data/raw/images/test \
    --batch-size 8
```

Output metrics:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- L1 Loss (Mean Absolute Error)

## Inference

Run inference on a single image:

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pth \
    --image input.jpg \
    --mask mask.png \
    --output result.png \
    --save-comparison
```

The mask should be a binary image where white pixels indicate regions to remove.

## Model Export

Export trained model for deployment:

### ONNX Format

```bash
python scripts/export_model.py \
    --checkpoint checkpoints/best_model.pth \
    --output models/generator.onnx \
    --format onnx
```

### TorchScript Format

```bash
python scripts/export_model.py \
    --checkpoint checkpoints/best_model.pth \
    --output models/generator.pt \
    --format torchscript
```

## Training Tips

### Memory Optimization

If you encounter OOM errors:

1. Reduce batch size in config
2. Enable gradient accumulation:
   ```yaml
   gradient_accumulation_steps: 2
   ```
3. Reduce image size to 128 or 192

### Convergence Issues

If training is unstable:

1. Reduce learning rates:
   ```yaml
   optimizer:
     generator:
       lr: 0.0001
     discriminator:
       lr: 0.0001
   ```

2. Adjust GAN weight:
   ```yaml
   loss:
     gan_weight: 0.05  # Lower value
   ```

3. Try different adversarial loss:
   ```yaml
   loss:
     adversarial_loss_type: "hinge"  # Instead of "lsgan"
   ```

### Data Augmentation

Increase augmentation probability for better generalization:

```yaml
data:
  augmentation_prob: 0.9
```

## Architecture Details

### Generator
- Partial Convolution U-Net with 4 encoder-decoder levels
- Attention gates for feature refinement
- Skip connections for detail preservation

### Discriminators
- Global: PatchGAN for overall image quality
- Local: Focused on inpainted regions
- Spectral normalization for training stability

### Feature Extractor
- VGG-style 5-block network
- Used for perceptual and style losses
- Trained from scratch (no transfer learning)

## Performance Benchmarks

Expected training time on RTX 3090:
- 100 epochs with 10K images: ~8-10 hours
- Batch size 8, image size 256

Expected metrics on validation set:
- PSNR: 25-30 dB
- SSIM: 0.85-0.92

## Troubleshooting

### CUDA Out of Memory
- Reduce batch_size
- Enable gradient accumulation
- Use smaller image_size

### NaN Losses
- Reduce learning rates
- Check data normalization
- Reduce GAN weight

### Poor Quality Results
- Train longer (100+ epochs)
- Increase perceptual/style weights
- Use more training data
- Adjust mask generation parameters

## Advanced Features

### Custom Loss Functions

Modify `src/training/losses.py` to add custom loss components.

### Custom Augmentations

Edit `src/data/augmentations.py` to add domain-specific augmentations.

### Video Inpainting

Use `VideoInpaintingDataset` for temporal consistency:

```python
from src.data.dataset import VideoInpaintingDataset

dataset = VideoInpaintingDataset(
    video_dir='data/videos',
    mask_config=mask_config,
    num_frames=5
)
```

## Citation

If you use this training pipeline in your research, please cite:

```bibtex
@software{neuralerase_pro,
  title={NeuralErase Pro: Advanced Image Inpainting},
  author={Your Name},
  year={2024}
}
```

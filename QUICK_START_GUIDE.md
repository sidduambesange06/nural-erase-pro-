# NeuralErase Pro - Quick Start Guide

## 🚀 Get Started in 5 Minutes

This guide will get you training in the fastest way possible.

## Prerequisites

- Python 3.9+
- NVIDIA GPU with CUDA (recommended)
- 16GB RAM minimum

## Step 1: Install (2 minutes)

```bash
# Clone/download the repository
cd neuralerase-pro

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Setup Dataset (1 minute)

### Option A: Quick Test (Recommended for first run)

```bash
python scripts/quick_start.py --num-samples 1000
```

This creates 1000 synthetic images for testing.

### Option B: Your Own Images

```bash
python scripts/split_dataset.py \
    --input /path/to/your/images \
    --output data/raw/images
```

## Step 3: Verify (30 seconds)

```bash
python scripts/verify_dataset.py --data-dir data/raw/images
```

Should show:
```
✓ Found: train/
✓ Found: val/
Total images: 1000
Valid images: 1000
✓ Dataset verification passed!
```

## Step 4: Train (1 minute to start)

```bash
python scripts/train.py --config config/train_config.yaml
```

You should see:
```
Using device: cuda
Creating models...
Generator parameters: 8,234,563
Creating dataloaders...
Training samples: 800
Validation samples: 100
Starting training...
Epoch 0: 100%|████████| 100/100 [00:45<00:00]
```

## Step 5: Monitor (30 seconds)

Open a new terminal:

```bash
tensorboard --logdir logs
```

Open browser to: http://localhost:6006

You'll see:
- Loss curves
- Validation metrics
- Sample outputs

## That's It! 🎉

Your model is now training!

## What Happens During Training?

1. **Data Loading:** Images are loaded and augmented
2. **Mask Generation:** Random masks are created automatically
3. **Training:** Generator and discriminators train alternately
4. **Validation:** Metrics computed every epoch
5. **Checkpointing:** Best models saved automatically

## Where Are My Results?

- **Checkpoints:** `checkpoints/best_model.pth`
- **Logs:** `logs/` (view with TensorBoard)
- **Config:** `config/train_config.yaml`

## Quick Commands Reference

```bash
# Train
python scripts/train.py --config config/train_config.yaml

# Resume training
python scripts/train.py --resume checkpoints/checkpoint_epoch_50.pth

# Evaluate
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth

# Inference
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pth \
    --image input.jpg \
    --mask mask.png \
    --output result.png

# Monitor
tensorboard --logdir logs

# Verify dataset
python scripts/verify_dataset.py --data-dir data/raw/images
```

## Common Adjustments

### Faster Training (Lower Quality)
Edit `config/train_config.yaml`:
```yaml
training:
  batch_size: 4
  num_epochs: 10
data:
  image_size: 128
```

### Better Quality (Slower)
```yaml
training:
  batch_size: 16
  num_epochs: 200
data:
  image_size: 512
```

### Out of Memory?
```yaml
training:
  batch_size: 2
data:
  image_size: 256
```

## Expected Training Time

| Dataset Size | Epochs | GPU | Time |
|-------------|--------|-----|------|
| 1K images | 10 | RTX 3090 | ~30 min |
| 10K images | 100 | RTX 3090 | ~8 hours |
| 100K images | 200 | RTX 3090 | ~3 days |

## Troubleshooting

### "No images found"
```bash
# Check directory structure
ls data/raw/images/train/
ls data/raw/images/val/

# Should show image files
```

### "CUDA out of memory"
```bash
# Reduce batch size in config/train_config.yaml
training:
  batch_size: 2
```

### "ModuleNotFoundError"
```bash
# Reinstall dependencies
pip install -r requirements.txt
```

## Next Steps

1. ✅ Training started
2. 📊 Monitor with TensorBoard
3. ⏳ Wait for training to complete
4. 🎯 Evaluate on test set
5. 🖼️ Run inference on new images

## Full Documentation

- **Complete Setup:** [SETUP.md](SETUP.md)
- **Training Guide:** [docs/TRAINING.md](docs/TRAINING.md)
- **Dataset Guide:** [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md)
- **Phase 3 Summary:** [PHASE3_COMPLETE.md](PHASE3_COMPLETE.md)

## Need Help?

1. Check [SETUP.md](SETUP.md) for detailed instructions
2. Run `python scripts/verify_dataset.py` to diagnose issues
3. Check TensorBoard logs for training progress
4. Review configuration in `config/train_config.yaml`

---

**You're all set!** Your model is training and will automatically save the best checkpoints. Check TensorBoard to monitor progress! 🚀

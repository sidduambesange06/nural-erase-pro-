# 📚 Dataset Quick Reference

## 🎯 Quick Stats

- **Total Files:** 100,004
- **Images:** 25,001 TIFF files
- **Masks:** 25,001 TIFF files
- **Probe Masks:** 25,001 TIFF files
- **Graph Annotations:** 25,001 JSON files
- **Split:** 80% Train / 10% Val / 10% Test

## 📂 File Locations

### Images
```
data/raw/images/train/    # 20,000 images
data/raw/images/val/      # 2,500 images
data/raw/images/test/     # 2,501 images
```

### Masks
```
data/raw/masks/train/     # 20,000 masks
data/raw/masks/val/       # 2,500 masks
data/raw/masks/test/      # 2,501 masks
```

### Annotations
```
data/annotations/probe_masks/train/    # 20,000 probe masks
data/annotations/probe_masks/val/      # 2,500 probe masks
data/annotations/probe_masks/test/     # 2,501 probe masks

data/annotations/graphs/train/         # 20,000 JSON files
data/annotations/graphs/val/           # 2,500 JSON files
data/annotations/graphs/test/          # 2,501 JSON files
```

## ⚡ Quick Commands

### Verify Dataset
```bash
python scripts/verify_dataset.py --data-dir data/raw/images
```

### Start Training
```bash
python scripts/train.py --config config/train_config.yaml
```

### Run Inference
```bash
python scripts/inference.py --image path/to/image.tif --mask path/to/mask.tif
```

### Launch UI
```bash
python src/ui/main_window.py
```

## 📊 Image Info

- **Format:** TIFF
- **Size Range:** 180x133 to 640x640 pixels
- **Average Size:** 587x475 pixels
- **Small Images (<256px):** 173 files (0.7%)

## 🔧 Config Updated

The training config has been updated:
```yaml
data:
  train_dir: "data/raw/images/train"
  val_dir: "data/raw/images/val"
  test_dir: "data/raw/images/test"
  mask_dir: "data/raw/masks"
```

## ✅ Ready to Train!

Everything is set up. Just run:
```bash
python scripts/train.py --config config/train_config.yaml
```

# NeuralErase Pro

Advanced AI-powered image and video inpainting system using deep learning.

## 🎯 Overview

NeuralErase Pro is a production-ready image inpainting system that uses Partial Convolution U-Net with GAN training to remove objects and fill regions with photorealistic content.

## ✨ Features

- 🎨 **High-Quality Inpainting** - State-of-the-art Partial Convolution U-Net
- 🚀 **Fast Training** - Mixed precision (FP16) with gradient accumulation
- 📊 **Multiple Quality Modes** - Fast, Balanced, and Quality inference
- 🎬 **Video Support** - Temporal consistency with optical flow
- 📦 **Model Export** - ONNX and TorchScript formats
- 🔧 **Flexible Configuration** - Environment variables and YAML configs
- 📈 **Monitoring** - TensorBoard integration
- 🧪 **Comprehensive Testing** - Unit tests for all components

## 🚀 Quick Start

### 1. Setup (5 minutes)

```bash
# Clone repository
cd neuralerase-pro

# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset (2 minutes)

```bash
# Quick test with synthetic data
python scripts/quick_start.py --num-samples 1000

# Or use your own images
python scripts/split_dataset.py \
    --input /path/to/your/images \
    --output data/raw/images
```

### 3. Train (Hours to Days)

```bash
# Start training
python scripts/train.py --config config/train_config.yaml

# Monitor with TensorBoard (new terminal)
tensorboard --logdir logs
```

### 4. Inference (Seconds)

```bash
python scripts/inference.py \
    --checkpoint checkpoints/best_model.pth \
    --image input.jpg \
    --mask mask.png \
    --output result.png
```

## 📖 Documentation

- **[QUICK_START_GUIDE.md](QUICK_START_GUIDE.md)** - Get started in 5 minutes
- **[SETUP.md](SETUP.md)** - Complete setup instructions
- **[END_TO_END_GUIDE.md](END_TO_END_GUIDE.md)** - Full pipeline guide
- **[docs/TRAINING.md](docs/TRAINING.md)** - Training guide
- **[docs/DATASET_SETUP.md](docs/DATASET_SETUP.md)** - Dataset preparation
- **[FINAL_STATUS_REPORT.md](FINAL_STATUS_REPORT.md)** - Project status

## 💻 Usage Examples

### Python API

```python
from src.inference import Inpainter, InferenceMode
import cv2

# Initialize inpainter
inpainter = Inpainter(
    checkpoint_path='checkpoints/best_model.pth',
    device='cuda',
    mode=InferenceMode.QUALITY,
    use_post_processing=True
)

# Load image and mask
image = cv2.imread('input.jpg')
mask = cv2.imread('mask.png', cv2.IMREAD_GRAYSCALE)

# Inpaint
result = inpainter.inpaint(image, mask)

# Save result
cv2.imwrite('result.png', result)
```

### Video Processing

```python
from src.inference import Inpainter, VideoProcessor

# Initialize
inpainter = Inpainter('checkpoints/best_model.pth')
video_processor = VideoProcessor(
    inpainter,
    use_optical_flow=True,
    temporal_smoothing=0.3
)

# Process video
video_processor.process_video(
    video_path='input.mp4',
    mask_path='mask.mp4',
    output_path='output.mp4'
)
```

### Batch Processing

```python
from src.inference import Inpainter
from pathlib import Path
import cv2

inpainter = Inpainter('checkpoints/best_model.pth')

for img_path in Path('inputs').glob('*.jpg'):
    image = cv2.imread(str(img_path))
    mask = cv2.imread(f'masks/{img_path.name}', cv2.IMREAD_GRAYSCALE)
    result = inpainter.inpaint(image, mask)
    cv2.imwrite(f'outputs/{img_path.name}', result)
```

## 🏗️ Architecture

### Models
- **Generator:** Partial Convolution U-Net with attention gates
- **Discriminators:** Global + Local PatchGAN with spectral normalization
- **Feature Extractor:** VGG-style network for perceptual/style losses

### Loss Functions
- L1 Reconstruction Loss
- SSIM (Structural Similarity)
- Perceptual Loss
- Style Loss (Gram matrix)
- Total Variation Loss
- Adversarial Loss (LSGAN/Hinge)

### Training Features
- Mixed precision (FP16)
- Gradient accumulation
- Automatic checkpoint management
- TensorBoard logging
- Multiple quality modes

## 📊 Performance

### Expected Metrics
- **PSNR:** 25-30 dB
- **SSIM:** 0.85-0.92
- **FID:** 20-40

### Training Time (RTX 3090)
- 10K images, 100 epochs: ~8-10 hours
- Batch size 8, image size 256

### Inference Speed
- **Fast mode:** ~50ms per image
- **Balanced mode:** ~100ms per image
- **Quality mode:** ~200ms per image

## 🔧 Configuration

All settings are controlled via `.env` file:

```bash
# Hardware
DEVICE=cuda
BATCH_SIZE=8
NUM_WORKERS=4

# Training
NUM_EPOCHS=100
LR_GENERATOR=0.0002
USE_MIXED_PRECISION=true

# Inference
INFERENCE_MODE=balanced
USE_POST_PROCESSING=true
USE_POISSON_BLENDING=true

# Video
USE_OPTICAL_FLOW=true
TEMPORAL_SMOOTHING=0.3
```

## 📁 Project Structure

```
neuralerase-pro/
├── src/
│   ├── data/          # Data pipeline
│   ├── models/        # Neural networks
│   ├── training/      # Training components
│   ├── inference/     # Inference engine
│   └── utils/         # Utilities
├── scripts/           # Executable scripts
├── config/            # YAML configurations
├── tests/             # Unit tests
├── docs/              # Documentation
├── data/              # Dataset directory
├── checkpoints/       # Saved models
├── logs/              # TensorBoard logs
└── outputs/           # Results
```

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test
python -m pytest tests/test_training.py -v
```

## 📦 Model Export

### ONNX Export
```bash
python scripts/export_model.py \
    --checkpoint checkpoints/best_model.pth \
    --output models/generator.onnx \
    --format onnx
```

### TorchScript Export
```bash
python scripts/export_model.py \
    --checkpoint checkpoints/best_model.pth \
    --output models/generator.pt \
    --format torchscript
```

## 🛠️ Requirements

- Python 3.9+
- PyTorch 2.0.1+
- CUDA 11.7+ (for GPU)
- 16GB RAM (32GB recommended)
- NVIDIA GPU with 8GB+ VRAM (recommended)

## 📝 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- Partial Convolutions for Image Inpainting (Liu et al.)
- Generative Adversarial Networks
- U-Net Architecture
- Perceptual Losses for Real-Time Style Transfer

## 📞 Support

For issues and questions:
1. Check [documentation](docs/)
2. Run verification scripts
3. Review [FINAL_STATUS_REPORT.md](FINAL_STATUS_REPORT.md)

## 🎯 Status

- ✅ **Core System:** 100% Complete
- ✅ **Training Pipeline:** Production Ready
- ✅ **Inference Engine:** Production Ready
- ✅ **Documentation:** Comprehensive
- ⚠️ **Voice/NLP:** Optional (not implemented)
- ⚠️ **UI:** Optional (not implemented)

## 🚀 Getting Started

1. Follow [QUICK_START_GUIDE.md](QUICK_START_GUIDE.md)
2. Prepare dataset with [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md)
3. Train model with [docs/TRAINING.md](docs/TRAINING.md)
4. Run inference with Python API or CLI

---

**Ready to use!** Start with the [QUICK_START_GUIDE.md](QUICK_START_GUIDE.md) 🚀

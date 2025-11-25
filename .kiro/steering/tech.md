# Technology Stack

## Core Technologies

- **Python**: 3.9+
- **Deep Learning**: PyTorch 2.0.1, TorchVision 0.15.2
- **Computer Vision**: OpenCV 4.8.0, Albumentations 1.3.1
- **UI Framework**: PyQt5 5.15.9
- **Voice/NLP**: SpeechRecognition 3.10.0, pyttsx3 2.90, python-Levenshtein 0.21.1
- **Model Export**: ONNX 1.14.0, ONNX Runtime 1.15.1
- **Visualization**: Matplotlib 3.7.2, Plotly 5.16.1, TensorBoard 2.13.0

## Architecture Components

### Model Layer
- **Generator**: Custom Partial Convolution U-Net (4-level encoder-decoder with attention gates)
- **Discriminators**: Global and Local PatchGAN with spectral normalization
- **Feature Extractor**: VGG-style 5-block network for perceptual/style losses
- All models trained from scratch (no transfer learning)

### Intelligence Layer
- Speech-to-text using `speech_recognition` library
- Fuzzy command matching with Levenshtein distance
- Object detection with spatial/color filtering

### Application Layer
- PyQt5 desktop UI with OpenGL-accelerated canvas
- Real-time visualization with split-view comparison
- Undo/redo stack (50 states max)

## Configuration

All configuration is YAML-based in the `config/` directory:
- `model_config.yaml`: Network architectures, layer dimensions, initialization
- `train_config.yaml`: Training hyperparameters, loss weights, optimization settings
- `ui_config.yaml`: Window settings, theme, tools, visualization modes
- `voice_config.yaml`: Voice recognition, TTS, NLP templates, object matching

## Common Commands

### Installation
```bash
pip install -r requirements.txt
# or
pip install -e .
```

### Training
```bash
python scripts/train.py --config config/train_config.yaml
```

### Inference
```bash
python scripts/inference.py --image path/to/image.jpg --mask path/to/mask.png
```

### Launch Desktop App
```bash
python src/ui/main_window.py
```

### Model Export
```bash
python scripts/export_model.py --format onnx --output models/generator.onnx
```

### Evaluation
```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth
```

## Development Practices

- Use mixed precision training (`torch.cuda.amp`) for efficiency
- Gradient accumulation for large effective batch sizes
- Checkpoint top 3 models based on validation SSIM
- TensorBoard logging for training visualization
- Type hints and dataclasses for data structures

# Project Structure

## Directory Organization

```
neuralerase-pro/
├── config/              # YAML configuration files
│   ├── model_config.yaml    # Network architectures
│   ├── train_config.yaml    # Training hyperparameters
│   ├── ui_config.yaml       # UI settings and themes
│   └── voice_config.yaml    # Voice/NLP configuration
│
├── src/                 # Source code
│   ├── models/              # Neural network architectures
│   │   ├── generator.py         # Partial Convolution U-Net
│   │   ├── discriminator.py     # Global/Local discriminators
│   │   ├── feature_extractor.py # VGG-style perceptual network
│   │   └── partial_conv.py      # Custom PartialConv2d layer
│   │
│   ├── training/            # Training pipeline
│   │   ├── trainer.py           # GAN training loop
│   │   ├── losses.py            # L1, SSIM, Perceptual, Style, TV, GAN
│   │   └── metrics.py           # PSNR, SSIM, FID evaluation
│   │
│   ├── data/                # Data loading and augmentation
│   │   ├── dataset.py           # PyTorch Dataset classes
│   │   ├── augmentation.py      # Albumentations pipeline
│   │   └── mask_generator.py    # Irregular mask creation
│   │
│   ├── inference/           # Model inference
│   │   ├── inpainter.py         # Main inference engine
│   │   ├── post_process.py      # Poisson blending, edge smoothing
│   │   └── video_processor.py   # Temporal consistency for video
│   │
│   ├── nlp/                 # Voice and NLP processing
│   │   ├── voice_handler.py     # Speech-to-text
│   │   ├── command_parser.py    # NLP intent extraction
│   │   ├── object_matcher.py    # Detection filtering
│   │   └── tts_engine.py        # Text-to-speech feedback
│   │
│   ├── ui/                  # PyQt5 desktop application
│   │   ├── main_window.py       # Main application window
│   │   ├── canvas.py            # Interactive drawing canvas
│   │   ├── tools.py             # Masking tools (brush, lasso, etc.)
│   │   ├── voice_panel.py       # Voice command interface
│   │   └── settings_dialog.py   # Configuration UI
│   │
│   └── utils/               # Shared utilities
│       ├── checkpoint.py        # Model save/load
│       ├── visualization.py     # Plotting and display
│       └── logger.py            # Logging utilities
│
├── scripts/             # Standalone scripts
│   ├── train.py             # Training entry point
│   ├── inference.py         # CLI inference
│   ├── evaluate.py          # Model evaluation
│   └── export_model.py      # ONNX/TorchScript export
│
├── data/                # Data storage
│   ├── raw/                 # Original images and masks
│   ├── processed/           # Preprocessed data
│   ├── annotations/         # Object detection annotations
│   └── voice_commands/      # Voice command history
│
├── checkpoints/         # Saved model weights
├── logs/                # TensorBoard logs
├── outputs/             # Inference results
├── notebooks/           # Jupyter notebooks for experiments
├── tests/               # Unit and integration tests
└── docs/                # Documentation
```

## Key Conventions

### Module Organization
- Each `src/` subdirectory represents a logical layer (models, training, inference, nlp, ui)
- Keep model architectures separate from training logic
- UI components are isolated from core ML functionality

### Configuration
- All hyperparameters and settings live in `config/*.yaml`
- No hardcoded values in source code
- Load configs using PyYAML at runtime

### Data Flow
1. **Training**: `data/` → `src/data/` → `src/training/` → `checkpoints/`
2. **Inference**: `checkpoints/` → `src/inference/` → `outputs/`
3. **UI**: User input → `src/ui/` → `src/inference/` → Display

### File Naming
- Snake_case for Python files and directories
- Descriptive names (e.g., `partial_conv.py` not `pconv.py`)
- Config files match their purpose (e.g., `model_config.yaml`)

### Import Patterns
- Use absolute imports from `src/` root
- Example: `from src.models.generator import Generator`
- Avoid circular dependencies between modules

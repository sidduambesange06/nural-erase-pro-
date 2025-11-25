# Design Document - NeuralErase Pro

## Overview

NeuralErase Pro is a production-grade image inpainting system that removes objects from images and videos using deep learning. The system is built on three main architectural layers:

1. **Model Layer**: Custom Partial Convolution U-Net generator, dual discriminators (global and local), and a VGG-style feature extractor - all trained from scratch without transfer learning
2. **Intelligence Layer**: Voice/NLP processing for natural language commands and object detection for automatic masking
3. **Application Layer**: Professional PyQt5 desktop interface with real-time visualization, multiple masking tools, and comprehensive project management

The design emphasizes modularity, allowing each component to be developed, tested, and optimized independently while maintaining clear interfaces between layers.

## Architecture

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     Application Layer                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ Main Window  │  │   Canvas     │  │ Voice Panel  │       │
│  │  (PyQt5)     │  │  (Drawing)   │  │   (Input)    │       │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘       │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                  │                  │
┌─────────┼──────────────────┼──────────────────┼─────────────┐
│         │    Intelligence Layer                │            │
│  ┌──────▼───────┐  ┌──────▼───────┐  ┌────────▼────────┐   │
│  │   Object     │  │   Command    │  │  Voice Handler  │   │
│  │   Matcher    │  │   Parser     │  │  (Speech-to-    │   │
│  │              │  │   (NLP)      │  │   Text)         │   │
│  └──────┬───────┘  └──────────────┘  └─────────────────┘   │
└─────────┼──────────────────────────────────────────────────┘
          │
┌─────────▼──────────────────────────────────────────────────┐
│                      Model Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Generator   │  │Discriminators│  │   Feature    │     │
│  │ (PartialConv │  │ (Global +    │  │  Extractor   │     │
│  │   U-Net)     │  │  Local)      │  │  (VGG-style) │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────────────────────────────────────────────┘
```

### Data Flow

**Training Pipeline:**
```
Images → Augmentation → Mask Generation → Generator → Discriminators
                                              ↓
                                    Feature Extractor
                                              ↓
                                    Loss Computation → Optimizer
```

**Inference Pipeline:**
```
User Input (Voice/GUI) → Command Parser → Object Matcher → Mask
                                                             ↓
Image + Mask → Generator → Post-Processing → Display/Export
```

## Components and Interfaces

### 1. Model Components

#### PartialConv2d Layer
**Purpose**: Custom convolutional layer that handles masked regions properly by updating the mask at each layer.

**Interface**:
```python
class PartialConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding)
    def forward(self, input: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]
```

**Key Features**:
- Automatic mask update based on valid pixel ratios
- He/Xavier weight initialization
- Returns both output tensor and updated mask

#### Generator (Partial Convolution U-Net)
**Purpose**: Main inpainting network that fills masked regions with plausible content.

**Architecture**:
- 4-level encoder with PartialConv layers (64→128→256→512 channels)
- Attention gates at skip connections
- 4-level decoder with upsampling (512→256→128→64 channels)
- Tanh activation for output normalization to [-1, 1]

**Interface**:
```python
class Generator(nn.Module):
    def forward(self, image: Tensor, mask: Tensor) -> Dict[str, Tensor]
    # Returns: {'output': Tensor, 'features': List[Tensor]}
```

#### Discriminators
**Purpose**: Evaluate realism of inpainted images during adversarial training.

**Global Discriminator**:
- Processes full 256x256 images
- 5 convolutional layers with spectral normalization
- Outputs single scalar (real/fake)

**Local Discriminator**:
- Processes cropped regions around inpainted areas
- 4 convolutional layers with spectral normalization
- Focuses on fine details and texture

**Interface**:
```python
class GlobalDiscriminator(nn.Module):
    def forward(self, image: Tensor) -> Tensor

class LocalDiscriminator(nn.Module):
    def forward(self, image: Tensor, bbox: Tuple[int, int, int, int]) -> Tensor
```

#### Feature Extractor
**Purpose**: Lightweight VGG-style network for computing perceptual and style losses.

**Architecture**:
- 5 blocks of convolutions (64→128→256→512→512 channels)
- ReLU activations, max pooling
- Trained from scratch alongside the generator

**Interface**:
```python
class FeatureExtractor(nn.Module):
    def forward(self, image: Tensor) -> List[Tensor]
    # Returns features from all 5 blocks
```

### 2. Training Components

#### Trainer
**Purpose**: Orchestrates GAN training with alternating updates and mixed precision.

**Key Responsibilities**:
- Alternate between discriminator and generator updates (1:1 ratio)
- Apply gradient penalty/R1 regularization
- Use torch.cuda.amp for mixed precision
- Save top-3 checkpoints based on validation SSIM
- Log metrics to TensorBoard

**Interface**:
```python
class Trainer:
    def train_epoch(self) -> Dict[str, float]
    def validate(self) -> Dict[str, float]
    def save_checkpoint(self, metrics: Dict[str, float])
```

#### Loss Functions
**Purpose**: Comprehensive loss computation for high-quality inpainting.

**Components**:
1. **L1 Loss**: Pixel-wise reconstruction
2. **SSIM Loss**: Structural similarity (implemented from scratch)
3. **Perceptual Loss**: L2 distance in feature space
4. **Style Loss**: Gram matrix difference
5. **Total Variation Loss**: Smoothness penalty
6. **Adversarial Loss**: GAN loss from discriminators

**Interface**:
```python
class InpaintingLoss:
    def compute_generator_loss(self, real, fake, mask, features) -> Dict[str, Tensor]
    def compute_discriminator_loss(self, real, fake) -> Tensor
```

**Loss Weights** (configurable in train_config.yaml):
- L1: 1.0
- SSIM: 0.5
- Perceptual: 0.1
- Style: 250.0
- TV: 0.1
- Adversarial: 0.01

#### Metrics
**Purpose**: Quantitative evaluation of inpainting quality.

**Implemented Metrics**:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- FID (Fréchet Inception Distance using Feature Extractor)
- Inference speed (FPS)

### 3. Data Pipeline Components

#### Dataset
**Purpose**: Load and preprocess images with masks for training.

**Features**:
- Train/val/test split support
- Random augmentations (rotation, flip, color jitter)
- Irregular mask generation
- Normalization to [-1, 1]

**Interface**:
```python
class InpaintingDataset(Dataset):
    def __getitem__(self, idx) -> Dict[str, Tensor]
    # Returns: {'image': Tensor, 'mask': Tensor, 'ground_truth': Tensor}
```

#### Mask Generator
**Purpose**: Create realistic irregular masks for training.

**Features**:
- Random shapes (rectangles, ellipses, free-form strokes)
- Configurable size range (10-50% of image)
- Multiple disconnected regions

**Interface**:
```python
class MaskGenerator:
    def generate(self, height: int, width: int) -> np.ndarray
```

### 4. Intelligence Components

#### Voice Handler
**Purpose**: Convert speech to text for voice commands.

**Features**:
- Push-to-talk and continuous listening modes
- Multi-language support (English, Spanish, Hindi, French, Chinese)
- Uses speech_recognition library with Google Speech API

**Interface**:
```python
class VoiceHandler:
    def listen(self, mode: str = 'push-to-talk') -> Optional[str]
    def set_language(self, lang_code: str)
```

#### Command Parser
**Purpose**: Extract structured intent from natural language text.

**Features**:
- Fuzzy matching for typo tolerance (Levenshtein distance)
- Extracts: action, object, location, color, quantity
- Template-based parsing with regex patterns

**Interface**:
```python
class CommandParser:
    def parse(self, text: str) -> Dict[str, Any]
    # Returns: {'action': str, 'object': str, 'location': str, 'color': str, 'quantity': int}
```

**Example Commands**:
- "Remove the red car on the left"
- "Delete all people in the background"
- "Erase the sign in the top right corner"

#### Object Matcher
**Purpose**: Filter detected objects based on parsed command attributes.

**Features**:
- Class filtering (person, car, sign, etc.)
- Spatial filtering (left, right, top, bottom, center)
- Color filtering using dominant color extraction
- Confidence threshold filtering

**Interface**:
```python
class ObjectMatcher:
    def filter_objects(self, detections: List[Detection], criteria: Dict) -> List[Detection]
```

#### TTS Engine
**Purpose**: Provide audio feedback for completed actions.

**Features**:
- Uses pyttsx3 for text-to-speech
- Configurable voice and speed
- Announces action results

**Interface**:
```python
class TTSEngine:
    def speak(self, text: str)
    def set_voice(self, voice_id: str)
```

### 5. UI Components

#### Main Window
**Purpose**: Primary application window with all UI elements.

**Layout**:
- Menu bar (File, Edit, View, Tools, Help)
- Toolbar with quick-access tool buttons
- Central canvas area for image display
- Dockable panels (tools, settings, history)
- Status bar with metrics and progress

**Interface**:
```python
class MainWindow(QMainWindow):
    def load_image(self, path: str)
    def process_inpainting(self)
    def update_display(self, result: np.ndarray)
```

#### Canvas
**Purpose**: Interactive drawing area for image display and mask creation.

**Features**:
- OpenGL-accelerated rendering
- Mouse event handling for drawing
- Zoom (10%-500%) and pan
- Layer management (image, mask, overlay)

**Interface**:
```python
class Canvas(QWidget):
    def set_tool(self, tool: Tool)
    def draw_mask(self, points: List[Tuple[int, int]])
    def get_mask(self) -> np.ndarray
```

#### Masking Tools
**Purpose**: Various tools for creating and editing masks.

**Available Tools**:
1. **Freehand Brush**: Variable size and opacity
2. **Smart Selection**: Edge-aware selection
3. **Magic Wand**: Color-based selection with tolerance
4. **Polygon Lasso**: Click-to-define polygon
5. **Rectangle/Ellipse**: Geometric shapes

**Undo/Redo**:
- Stack-based history (max 50 states)
- Stores mask snapshots

#### Voice Panel
**Purpose**: Interface for voice command input and history.

**Features**:
- Text input field for manual commands
- Speak button for voice activation
- Command history list
- Waveform visualization during recording

#### Visualization Components
**Purpose**: Display results and quality metrics.

**Features**:
- Split-view comparison with draggable slider
- Overlay modes (Original, Mask, Result, Difference)
- Real-time metrics (PSNR, SSIM, FPS)
- Confidence heatmap using Monte Carlo dropout

### 6. Inference Components

#### Inpainter
**Purpose**: Core inference engine for image inpainting.

**Features**:
- Multiple modes (Fast/Quality/Balanced)
- Post-processing pipeline
- GPU/CPU toggle
- Batch processing support

**Interface**:
```python
class Inpainter:
    def inpaint(self, image: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray
    def set_model(self, checkpoint_path: str)
```

**Post-Processing Pipeline**:
1. Poisson blending (adjustable strength)
2. Bilateral filtering for edge smoothing
3. Histogram matching for color correction

#### Video Processor
**Purpose**: Handle video inpainting with temporal consistency.

**Features**:
- Optical flow-based mask propagation
- Exponential moving average for temporal smoothing
- Frame-by-frame processing with progress tracking

**Interface**:
```python
class VideoProcessor:
    def process_video(self, video_path: str, mask: np.ndarray) -> str
    def propagate_mask(self, frame1: np.ndarray, frame2: np.ndarray, mask: np.ndarray) -> np.ndarray
```

## Data Models

All data structures use Python dataclasses for type safety and immutability where appropriate.

### Core Data Models

```python
@dataclass
class Detection:
    """Object detection result"""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    dominant_color: Tuple[int, int, int]  # RGB

@dataclass
class Command:
    """Parsed voice/text command"""
    action: str  # 'remove', 'delete', 'erase'
    object: Optional[str]  # 'car', 'person', 'sign'
    location: Optional[str]  # 'left', 'right', 'top', 'bottom'
    color: Optional[str]  # 'red', 'blue', 'green'
    quantity: Optional[int]  # 1, 2, 'all'

@dataclass
class InpaintingResult:
    """Result of inpainting operation"""
    output_image: np.ndarray
    mask_used: np.ndarray
    metrics: Dict[str, float]  # PSNR, SSIM, inference_time
    confidence_map: Optional[np.ndarray]

@dataclass
class ProjectState:
    """Saved project state"""
    image: np.ndarray
    mask: np.ndarray
    settings: Dict[str, Any]
    history: List[np.ndarray]  # Undo/redo stack
    timestamp: datetime

@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    batch_size: int
    learning_rate: float
    num_epochs: int
    loss_weights: Dict[str, float]
    checkpoint_dir: str
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Model Architecture Properties

**Property 1: Mask updates at each layer**
*For any* input image and mask, when passed through the Generator, the mask should be updated at each PartialConv layer based on valid pixel ratios.
**Validates: Requirements 1.1**

**Property 2: Output value range constraint**
*For any* input image and mask, the Generator output should have all pixel values in the range [-1, 1] due to tanh activation.
**Validates: Requirements 1.4**

**Property 3: Forward pass returns features**
*For any* input image and mask, the Generator forward pass should return both the output image and intermediate feature maps.
**Validates: Requirements 1.3**

**Property 4: Weight initialization distribution**
*For any* PartialConv2d layer, the initialized weights should follow He or Xavier distribution statistics.
**Validates: Requirements 1.5**

### Training Properties

**Property 5: Alternating updates**
*For any* training step, the system should alternate between exactly one discriminator update and one generator update.
**Validates: Requirements 2.2**

**Property 6: Discriminator regularization**
*For any* discriminator loss computation, the loss should include gradient penalty or R1 regularization terms.
**Validates: Requirements 2.3**

**Property 7: Top-K checkpoint management**
*For any* sequence of validation runs, only the top 3 checkpoints by SSIM score should be retained.
**Validates: Requirements 2.5**

**Property 8: Loss composition**
*For any* generator loss computation, the total loss should be a weighted combination of exactly 6 components: L1, SSIM, Perceptual, Style, TV, and Adversarial.
**Validates: Requirements 3.1**

**Property 9: Perceptual loss uses feature extractor**
*For any* perceptual loss computation, features should be extracted from the custom Feature Extractor and L2 distance computed.
**Validates: Requirements 3.2**

**Property 10: Style loss uses Gram matrices**
*For any* style loss computation, Gram matrices should be computed from feature maps and their difference measured.
**Validates: Requirements 3.3**

**Property 11: Total variation penalizes gradients**
*For any* TV loss computation, pixel-wise gradients should be computed and penalized.
**Validates: Requirements 3.4**

### UI Interaction Properties

**Property 12: Undo/redo stack limit**
*For any* sequence of mask edits, the undo/redo stack should never exceed 50 states, discarding oldest when full.
**Validates: Requirements 4.3**

**Property 13: Brush size and opacity update**
*For any* brush size or opacity adjustment, the tool should immediately reflect the new values in subsequent drawing operations.
**Validates: Requirements 4.4**

**Property 14: Multi-object selection**
*For any* set of detected objects, the system should allow simultaneous selection of multiple objects.
**Validates: Requirements 6.4**

**Property 15: Detection filtering**
*For any* set of detections and filter criteria, only detections matching the selected categories should be visible.
**Validates: Requirements 6.5**

### Voice and NLP Properties

**Property 16: Multi-language speech recognition**
*For any* supported language (English, Spanish, Hindi, French, Chinese), the Voice Handler should convert speech to text.
**Validates: Requirements 5.2**

**Property 17: Command parsing with fuzzy matching**
*For any* text command with typos, the Command Parser should extract action, object, location, color, and quantity using fuzzy matching.
**Validates: Requirements 5.3**

**Property 18: Object filtering by attributes**
*For any* set of detections and parsed command, the Object Matcher should filter objects by class, spatial location, and dominant color.
**Validates: Requirements 5.4**

**Property 19: TTS feedback on completion**
*For any* completed action, the system should provide text-to-speech feedback announcing the result.
**Validates: Requirements 5.5**

**Property 20: Mask generation from detection**
*For any* clicked detected object, the system should automatically generate a precise mask for that object.
**Validates: Requirements 6.3**

### Video Processing Properties

**Property 21: Optical flow mask propagation**
*For any* pair of consecutive video frames, masks should be propagated using optical flow.
**Validates: Requirements 7.2**

**Property 22: Temporal smoothing with EMA**
*For any* sequence of video frames, inpainting results should be temporally smoothed using exponential moving average.
**Validates: Requirements 7.3**

**Property 23: Batch processing all frames**
*For any* video with N frames, batch processing should inpaint all N frames with the propagated mask.
**Validates: Requirements 7.4**

**Property 24: Video export with codec settings**
*For any* processed video, the exported file should use the configured codec and quality settings.
**Validates: Requirements 7.5**

### Visualization Properties

**Property 25: Metrics computation on completion**
*For any* completed inpainting operation, both PSNR and SSIM metrics should be computed and displayed.
**Validates: Requirements 8.3**

**Property 26: Confidence heatmap with MC dropout**
*For any* inference with uncertainty estimation enabled, a confidence heatmap should be generated using Monte Carlo dropout.
**Validates: Requirements 8.5**

### Post-Processing Properties

**Property 27: Poisson blending application**
*For any* inpainting result with post-processing enabled, Poisson blending should be applied with the configured strength.
**Validates: Requirements 9.2**

**Property 28: Edge smoothing with bilateral filter**
*For any* inpainting result with edge smoothing enabled, bilateral filtering should be applied to blend inpainted regions.
**Validates: Requirements 9.3**

**Property 29: Color correction with histogram matching**
*For any* inpainting result with color correction enabled, histogram matching should be performed between inpainted and surrounding regions.
**Validates: Requirements 9.4**

**Property 30: Export format support**
*For any* export operation, the system should save results in the specified format (PNG, JPEG, or PSD) with correct resolution and quality.
**Validates: Requirements 9.5**

### Training Monitoring Properties

**Property 31: TensorBoard logging**
*For any* training step with TensorBoard enabled, metrics and sample images should be written to TensorBoard logs.
**Validates: Requirements 10.4**

### Data Pipeline Properties

**Property 32: Dataset split ratios**
*For any* dataset preparation, images should be split into train/val/test sets according to the configured ratios.
**Validates: Requirements 11.1**

**Property 33: Augmentation application**
*For any* training batch, random augmentations (rotation, flipping, color jitter, mask generation) should be applied.
**Validates: Requirements 11.2**

**Property 34: Irregular mask generation**
*For any* mask generation request, the created mask should have random shapes, sizes, and positions.
**Validates: Requirements 11.4**

**Property 35: Gradient accumulation**
*For any* training configuration where batch size exceeds GPU memory, gradient accumulation should be used to simulate larger batches.
**Validates: Requirements 11.5**

### Evaluation Properties

**Property 36: PSNR computation for all images**
*For any* evaluation run, PSNR should be computed for all test images.
**Validates: Requirements 12.1**

**Property 37: SSIM computation for all images**
*For any* evaluation run, SSIM should be computed for all test images.
**Validates: Requirements 12.2**

**Property 38: Perceptual distance with feature extractor**
*For any* evaluation run, perceptual distance should be computed using the custom Feature Extractor.
**Validates: Requirements 12.3**

**Property 39: FID with feature extractor**
*For any* evaluation run, FID should be computed using feature statistics from the Feature Extractor.
**Validates: Requirements 12.4**

**Property 40: Evaluation report completeness**
*For any* completed evaluation, the report should contain average metrics, inference speed (FPS), and per-image results.
**Validates: Requirements 12.5**

### Model Export Properties

**Property 41: ONNX export excludes discriminators**
*For any* ONNX export, the exported model should contain only the Generator, excluding discriminators.
**Validates: Requirements 13.1**

**Property 42: ONNX optimization**
*For any* ONNX export, onnx-simplifier should be applied to optimize the computation graph.
**Validates: Requirements 13.2**

**Property 43: TorchScript export with tracing**
*For any* TorchScript export, torch.jit.trace should be used to create the model.
**Validates: Requirements 13.4**

**Property 44: FP16 conversion**
*For any* inference with half-precision enabled, the model should use FP16 data type.
**Validates: Requirements 13.5**

### Project Management Properties

**Property 45: Project save completeness**
*For any* project save operation, the .nep file should contain image, mask, settings, and edit history.
**Validates: Requirements 14.1**

**Property 46: Project load restoration**
*For any* project load operation, the complete state including undo/redo history should be restored.
**Validates: Requirements 14.2**

**Property 47: Export format correctness**
*For any* export in PNG/JPEG/PSD format, the output file should have the correct format with transparency or layers as appropriate.
**Validates: Requirements 14.3**

**Property 48: Comparison grid generation**
*For any* comparison request, a side-by-side before/after image should be generated.
**Validates: Requirements 14.4**

### Error Handling Properties

**Property 49: GPU OOM fallback**
*For any* operation that exceeds GPU memory, the system should automatically fall back to CPU processing with a warning.
**Validates: Requirements 15.1**

**Property 50: File loading error messages**
*For any* failed file loading operation, a specific error message with troubleshooting steps should be displayed.
**Validates: Requirements 15.2**

**Property 51: Voice recognition failure handling**
*For any* voice recognition failure, the Voice Handler should return None and prompt the user to retry.
**Validates: Requirements 15.3**

**Property 52: Input validation with exceptions**
*For any* invalid input, the system should validate and raise descriptive exceptions with suggested corrections.
**Validates: Requirements 15.4**

**Property 53: Crash recovery auto-save**
*For any* application crash, the system should attempt to auto-save the current project to a recovery file.
**Validates: Requirements 15.5**

## Error Handling

The system implements comprehensive error handling at multiple levels to ensure robustness and provide helpful feedback to users.

### GPU Memory Management
- **Detection**: Monitor GPU memory usage during operations
- **Fallback**: Automatically switch to CPU processing when GPU memory is insufficient
- **User Notification**: Display warning message explaining the fallback
- **Recovery**: Allow user to reduce batch size or image resolution to retry on GPU

### File I/O Errors
- **Invalid Formats**: Detect unsupported file formats and suggest valid alternatives
- **Corrupted Files**: Catch parsing errors and provide specific error messages
- **Permission Issues**: Handle read/write permission errors with troubleshooting steps
- **Missing Files**: Verify file existence before operations and suggest checking paths

### Voice Recognition Errors
- **No Audio Detected**: Return None and prompt user to check microphone
- **Recognition Failure**: Return None and suggest speaking more clearly or trying again
- **Language Mismatch**: Detect language and suggest switching to appropriate language mode
- **Network Issues**: Handle API failures gracefully with offline fallback suggestions

### Input Validation
- **Image Dimensions**: Validate minimum/maximum dimensions (32x32 to 4096x4096)
- **Mask Validity**: Ensure mask dimensions match image dimensions
- **Data Types**: Verify correct tensor types and value ranges
- **Configuration**: Validate all config parameters before training/inference

### Crash Recovery
- **Auto-Save**: Periodically save project state to temporary recovery file
- **State Serialization**: Capture complete application state including undo history
- **Recovery on Restart**: Detect recovery files on startup and offer to restore
- **Cleanup**: Remove recovery files after successful normal save

### Exception Hierarchy
```python
class NeuralEraseException(Exception):
    """Base exception for all NeuralErase errors"""
    pass

class ModelException(NeuralEraseException):
    """Errors related to model architecture or inference"""
    pass

class TrainingException(NeuralEraseException):
    """Errors during training process"""
    pass

class DataException(NeuralEraseException):
    """Errors in data loading or processing"""
    pass

class VoiceException(NeuralEraseException):
    """Errors in voice/NLP processing"""
    pass

class UIException(NeuralEraseException):
    """Errors in UI operations"""
    pass
```

## Testing Strategy

The testing strategy combines multiple approaches to ensure comprehensive coverage of functionality, correctness, and performance.

### Unit Testing

**Purpose**: Verify individual components work correctly in isolation.

**Framework**: pytest with pytest-cov for coverage reporting

**Coverage Areas**:
- Model components (PartialConv2d, Generator, Discriminators, Feature Extractor)
- Loss functions (L1, SSIM, Perceptual, Style, TV, Adversarial)
- Data pipeline (Dataset, MaskGenerator, Augmentations)
- NLP components (CommandParser, ObjectMatcher)
- Utility functions (checkpoint management, visualization)

**Example Unit Tests**:
```python
def test_partial_conv_mask_update():
    """Test that PartialConv2d updates mask correctly"""
    layer = PartialConv2d(3, 64, kernel_size=3, stride=1, padding=1)
    input = torch.randn(1, 3, 256, 256)
    mask = torch.ones(1, 1, 256, 256)
    mask[:, :, 100:150, 100:150] = 0  # Create hole
    
    output, updated_mask = layer(input, mask)
    
    assert output.shape == (1, 64, 256, 256)
    assert updated_mask.shape == (1, 1, 256, 256)
    assert updated_mask.min() >= 0 and updated_mask.max() <= 1

def test_command_parser_fuzzy_matching():
    """Test command parsing with typos"""
    parser = CommandParser()
    
    # Test with typo in "remove"
    result = parser.parse("remov the red car")
    assert result['action'] == 'remove'
    assert result['object'] == 'car'
    assert result['color'] == 'red'
```

### Property-Based Testing

**Purpose**: Verify universal properties hold across all valid inputs using randomized testing.

**Framework**: Hypothesis library configured for 100+ iterations per property

**Key Properties to Test**:
- Model architecture properties (mask updates, output ranges)
- Training properties (alternating updates, loss composition)
- UI properties (undo/redo limits, brush behavior)
- NLP properties (command parsing, object filtering)
- Video properties (temporal consistency)

**Property Test Configuration**:
```python
from hypothesis import given, settings, strategies as st

@given(
    image=st.integers(min_value=1, max_value=10).flatmap(
        lambda b: st.tuples(
            st.just(b),
            st.just(3),
            st.integers(min_value=64, max_value=512),
            st.integers(min_value=64, max_value=512)
        )
    ).map(lambda shape: torch.randn(*shape))
)
@settings(max_examples=100)
def test_generator_output_range(image):
    """Property: Generator output should always be in [-1, 1]"""
    generator = Generator()
    mask = torch.ones(image.shape[0], 1, image.shape[2], image.shape[3])
    
    with torch.no_grad():
        result = generator(image, mask)
        output = result['output']
    
    assert output.min() >= -1.0
    assert output.max() <= 1.0
```

**Property Test Tagging**:
Each property-based test must include a comment explicitly referencing the design document property:
```python
# Feature: neuralerase-pro, Property 2: Output value range constraint
```

### Integration Testing

**Purpose**: Verify end-to-end workflows function correctly with components working together.

**Test Scenarios**:
1. **Voice Command to Inpainting**:
   - User speaks command → Voice Handler → Command Parser → Object Matcher → Mask Generation → Inpainting → Display
   
2. **Manual Masking to Export**:
   - Load image → Draw mask with tools → Inpaint → Post-process → Export to file
   
3. **Video Processing Pipeline**:
   - Load video → Create mask on first frame → Propagate mask → Batch inpaint → Export video
   
4. **Training to Evaluation**:
   - Load dataset → Train model → Save checkpoint → Load checkpoint → Evaluate metrics

**Example Integration Test**:
```python
def test_voice_command_to_inpainting_workflow():
    """Test complete workflow from voice command to inpainting result"""
    # Setup
    app = MainWindow()
    app.load_image("test_image.jpg")
    
    # Simulate voice command
    command_text = "remove the red car on the left"
    parsed = app.command_parser.parse(command_text)
    
    # Match objects
    detections = app.detect_objects()
    matched = app.object_matcher.filter_objects(detections, parsed)
    
    # Generate mask
    mask = app.generate_mask_from_detections(matched)
    
    # Inpaint
    result = app.inpainter.inpaint(app.current_image, mask)
    
    # Verify
    assert result is not None
    assert result.shape == app.current_image.shape
    assert app.metrics['psnr'] > 0
    assert app.metrics['ssim'] > 0
```

### Performance Testing

**Purpose**: Ensure the system meets performance requirements for real-time usage.

**Performance Targets**:
- **Inference Speed**: >30 FPS for 256x256 images on GPU (RTX 3060 or better)
- **Training Speed**: >10 iterations/second with batch size 8
- **Memory Usage**: <4GB GPU memory for inference, <8GB for training
- **UI Responsiveness**: <100ms response time for tool interactions

**Benchmarking**:
```python
def benchmark_inference_speed():
    """Measure inference FPS on various image sizes"""
    generator = Generator().cuda()
    sizes = [256, 512, 1024]
    
    for size in sizes:
        image = torch.randn(1, 3, size, size).cuda()
        mask = torch.ones(1, 1, size, size).cuda()
        
        # Warmup
        for _ in range(10):
            _ = generator(image, mask)
        
        # Measure
        start = time.time()
        iterations = 100
        for _ in range(iterations):
            _ = generator(image, mask)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        fps = iterations / elapsed
        print(f"Size {size}x{size}: {fps:.2f} FPS")
        
        if size == 256:
            assert fps > 30, f"Inference too slow: {fps} FPS"
```

### Test Organization

**Directory Structure**:
```
tests/
├── unit/
│   ├── test_models.py
│   ├── test_losses.py
│   ├── test_data.py
│   ├── test_nlp.py
│   └── test_utils.py
├── property/
│   ├── test_model_properties.py
│   ├── test_training_properties.py
│   ├── test_ui_properties.py
│   └── test_nlp_properties.py
├── integration/
│   ├── test_workflows.py
│   ├── test_training_pipeline.py
│   └── test_inference_pipeline.py
├── performance/
│   ├── benchmark_inference.py
│   ├── benchmark_training.py
│   └── benchmark_ui.py
└── conftest.py  # Shared fixtures
```

### Continuous Testing

**Pre-commit Hooks**:
- Run unit tests on changed files
- Check code formatting (black, isort)
- Run linting (flake8, mypy)

**CI/CD Pipeline**:
- Run full unit test suite
- Run property-based tests (reduced iterations for speed)
- Run integration tests
- Generate coverage report (target: >80%)
- Run performance benchmarks on GPU runner

### Test Data

**Fixtures**:
- Sample images (various sizes, content types)
- Pre-generated masks (irregular, rectangular, complex)
- Trained model checkpoints (for inference testing)
- Voice command audio samples
- Object detection annotations

**Data Generation**:
- Use Hypothesis strategies for random test data
- Synthetic image generation for edge cases
- Procedural mask generation for varied patterns

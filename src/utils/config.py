"""
Configuration management using environment variables
"""

import os
from pathlib import Path
from typing import Any, Optional
from dotenv import load_dotenv


class Config:
    """Configuration manager for NeuralErase Pro."""
    
    def __init__(self, env_file: str = '.env'):
        """
        Load configuration from environment file.
        
        Args:
            env_file: Path to .env file
        """
        # Load .env file
        env_path = Path(env_file)
        if env_path.exists():
            load_dotenv(env_path)
            print(f"Loaded configuration from: {env_file}")
        else:
            print(f"Warning: {env_file} not found, using defaults")
        
        # Initialize configuration
        self._load_config()
    
    def _load_config(self):
        """Load all configuration from environment variables."""
        
        # Paths
        self.project_root = self._get_str('PROJECT_ROOT', '.')
        self.data_root = self._get_str('DATA_ROOT', 'data')
        self.train_dir = self._get_str('TRAIN_DIR', 'data/raw/images/train')
        self.val_dir = self._get_str('VAL_DIR', 'data/raw/images/val')
        self.test_dir = self._get_str('TEST_DIR', 'data/raw/images/test')
        self.checkpoint_dir = self._get_str('CHECKPOINT_DIR', 'checkpoints')
        self.log_dir = self._get_str('LOG_DIR', 'logs')
        self.output_dir = self._get_str('OUTPUT_DIR', 'outputs')
        self.models_dir = self._get_str('MODELS_DIR', 'models')
        
        # Hardware
        self.device = self._get_str('DEVICE', 'cuda')
        self.gpu_ids = self._get_str('GPU_IDS', '0')
        self.num_workers = self._get_int('NUM_WORKERS', 4)
        self.pin_memory = self._get_bool('PIN_MEMORY', True)
        
        # Training
        self.batch_size = self._get_int('BATCH_SIZE', 8)
        self.num_epochs = self._get_int('NUM_EPOCHS', 100)
        self.image_size = self._get_int('IMAGE_SIZE', 256)
        self.lr_generator = self._get_float('LR_GENERATOR', 0.0002)
        self.lr_discriminator = self._get_float('LR_DISCRIMINATOR', 0.0002)
        self.beta1 = self._get_float('BETA1', 0.5)
        self.beta2 = self._get_float('BETA2', 0.999)
        self.use_mixed_precision = self._get_bool('USE_MIXED_PRECISION', True)
        self.gradient_accumulation_steps = self._get_int('GRADIENT_ACCUMULATION_STEPS', 1)
        self.grad_clip_norm = self._get_float('GRAD_CLIP_NORM', 1.0)
        
        # Model Architecture
        self.generator_in_channels = self._get_int('GENERATOR_IN_CHANNELS', 3)
        self.generator_out_channels = self._get_int('GENERATOR_OUT_CHANNELS', 3)
        self.generator_base_channels = self._get_int('GENERATOR_BASE_CHANNELS', 64)
        self.generator_num_levels = self._get_int('GENERATOR_NUM_LEVELS', 4)
        self.use_attention = self._get_bool('USE_ATTENTION', True)
        
        self.discriminator_in_channels = self._get_int('DISCRIMINATOR_IN_CHANNELS', 3)
        self.discriminator_base_channels = self._get_int('DISCRIMINATOR_BASE_CHANNELS', 64)
        self.discriminator_num_layers = self._get_int('DISCRIMINATOR_NUM_LAYERS', 4)
        self.use_spectral_norm = self._get_bool('USE_SPECTRAL_NORM', True)
        self.use_local_discriminator = self._get_bool('USE_LOCAL_DISCRIMINATOR', True)
        
        # Loss Weights
        self.l1_weight = self._get_float('L1_WEIGHT', 1.0)
        self.ssim_weight = self._get_float('SSIM_WEIGHT', 1.0)
        self.perceptual_weight = self._get_float('PERCEPTUAL_WEIGHT', 0.1)
        self.style_weight = self._get_float('STYLE_WEIGHT', 120.0)
        self.tv_weight = self._get_float('TV_WEIGHT', 0.1)
        self.gan_weight = self._get_float('GAN_WEIGHT', 0.1)
        self.adversarial_loss_type = self._get_str('ADVERSARIAL_LOSS_TYPE', 'lsgan')
        
        # Data Augmentation
        self.augmentation_prob = self._get_float('AUGMENTATION_PROB', 0.8)
        self.mask_type = self._get_str('MASK_TYPE', 'irregular')
        self.max_vertex = self._get_int('MAX_VERTEX', 12)
        self.max_length = self._get_int('MAX_LENGTH', 100)
        self.max_brush_width = self._get_int('MAX_BRUSH_WIDTH', 40)
        self.min_num_strokes = self._get_int('MIN_NUM_STROKES', 1)
        self.max_num_strokes = self._get_int('MAX_NUM_STROKES', 5)
        self.mask_ratio_min = self._get_float('MASK_RATIO_MIN', 0.2)
        self.mask_ratio_max = self._get_float('MASK_RATIO_MAX', 0.4)
        
        # Training Schedule
        self.save_interval = self._get_int('SAVE_INTERVAL', 5)
        self.val_interval = self._get_int('VAL_INTERVAL', 1)
        self.log_frequency = self._get_int('LOG_FREQUENCY', 100)
        self.save_top_k = self._get_int('SAVE_TOP_K', 3)
        
        # Inference
        self.inference_checkpoint = self._get_str('INFERENCE_CHECKPOINT', 'checkpoints/best_model.pth')
        self.inference_mode = self._get_str('INFERENCE_MODE', 'balanced')
        self.inference_device = self._get_str('INFERENCE_DEVICE', 'cuda')
        self.use_poisson_blending = self._get_bool('USE_POISSON_BLENDING', True)
        self.use_bilateral_filter = self._get_bool('USE_BILATERAL_FILTER', True)
        self.use_histogram_matching = self._get_bool('USE_HISTOGRAM_MATCHING', False)
        self.use_post_processing = self._get_bool('USE_POST_PROCESSING', True)
        
        # Video Processing
        self.use_optical_flow = self._get_bool('USE_OPTICAL_FLOW', True)
        self.temporal_smoothing = self._get_float('TEMPORAL_SMOOTHING', 0.3)
        self.video_fps = self._get_int('VIDEO_FPS', 30)
        
        # UI
        self.ui_theme = self._get_str('UI_THEME', 'dark')
        self.ui_window_width = self._get_int('UI_WINDOW_WIDTH', 1280)
        self.ui_window_height = self._get_int('UI_WINDOW_HEIGHT', 720)
        self.ui_canvas_size = self._get_int('UI_CANVAS_SIZE', 512)
        self.default_brush_size = self._get_int('DEFAULT_BRUSH_SIZE', 20)
        self.default_brush_hardness = self._get_float('DEFAULT_BRUSH_HARDNESS', 0.8)
        self.undo_stack_size = self._get_int('UNDO_STACK_SIZE', 50)
        
        # Voice/NLP
        self.voice_enabled = self._get_bool('VOICE_ENABLED', False)
        self.voice_language = self._get_str('VOICE_LANGUAGE', 'en-US')
        self.voice_timeout = self._get_int('VOICE_TIMEOUT', 5)
        self.tts_enabled = self._get_bool('TTS_ENABLED', False)
        self.tts_rate = self._get_int('TTS_RATE', 150)
        self.tts_volume = self._get_float('TTS_VOLUME', 0.9)
        self.fuzzy_match_threshold = self._get_float('FUZZY_MATCH_THRESHOLD', 0.8)
        self.command_history_size = self._get_int('COMMAND_HISTORY_SIZE', 100)
        
        # Export
        self.export_format = self._get_str('EXPORT_FORMAT', 'onnx')
        self.export_opset_version = self._get_int('EXPORT_OPSET_VERSION', 11)
        self.export_dynamic_axes = self._get_bool('EXPORT_DYNAMIC_AXES', True)
        self.use_fp16_export = self._get_bool('USE_FP16_EXPORT', False)
        
        # Logging
        self.log_level = self._get_str('LOG_LEVEL', 'INFO')
        self.use_tensorboard = self._get_bool('USE_TENSORBOARD', True)
        self.tensorboard_port = self._get_int('TENSORBOARD_PORT', 6006)
        self.compute_fid = self._get_bool('COMPUTE_FID', False)
        self.fid_batch_size = self._get_int('FID_BATCH_SIZE', 50)
        
        # Performance
        self.prefetch_factor = self._get_int('PREFETCH_FACTOR', 2)
        self.persistent_workers = self._get_bool('PERSISTENT_WORKERS', True)
        self.benchmark_mode = self._get_bool('BENCHMARK_MODE', True)
        self.empty_cache_interval = self._get_int('EMPTY_CACHE_INTERVAL', 100)
        self.max_memory_allocated = self._get_float('MAX_MEMORY_ALLOCATED', 0.9)
        
        # Debugging
        self.debug_mode = self._get_bool('DEBUG_MODE', False)
        self.verbose = self._get_bool('VERBOSE', False)
        self.save_intermediate_results = self._get_bool('SAVE_INTERMEDIATE_RESULTS', False)
        self.profile_training = self._get_bool('PROFILE_TRAINING', False)
    
    def _get_str(self, key: str, default: str) -> str:
        """Get string value from environment."""
        return os.getenv(key, default)
    
    def _get_int(self, key: str, default: int) -> int:
        """Get integer value from environment."""
        value = os.getenv(key)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            print(f"Warning: Invalid integer for {key}, using default: {default}")
            return default
    
    def _get_float(self, key: str, default: float) -> float:
        """Get float value from environment."""
        value = os.getenv(key)
        if value is None:
            return default
        try:
            return float(value)
        except ValueError:
            print(f"Warning: Invalid float for {key}, using default: {default}")
            return default
    
    def _get_bool(self, key: str, default: bool) -> bool:
        """Get boolean value from environment."""
        value = os.getenv(key)
        if value is None:
            return default
        return value.lower() in ('true', '1', 'yes', 'on')
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
    
    def print_config(self):
        """Print current configuration."""
        print("\n" + "="*60)
        print("NeuralErase Pro Configuration")
        print("="*60)
        for key, value in sorted(self.to_dict().items()):
            print(f"{key:30s}: {value}")
        print("="*60 + "\n")


# Global configuration instance
config = Config()


if __name__ == '__main__':
    # Test configuration loading
    config.print_config()

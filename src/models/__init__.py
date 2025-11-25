"""
Neural network architectures for NeuralErase Pro
"""

from src.models.partial_conv import PartialConv2d
from src.models.generator import PartialConvUNet, Generator
from src.models.discriminator import (
    GlobalDiscriminator,
    LocalDiscriminator,
    MultiScaleDiscriminator,
    crop_local_region,
)
from src.models.feature_extractor import (
    PerceptualFeatureExtractor,
    VGGFeatureExtractor,
    compute_gram_matrix,
    normalize_features_for_loss,
)

# Alias for convenience
FeatureExtractor = PerceptualFeatureExtractor

__all__ = [
    "PartialConv2d",
    "PartialConvUNet",
    "Generator",
    "GlobalDiscriminator",
    "LocalDiscriminator",
    "MultiScaleDiscriminator",
    "crop_local_region",
    "PerceptualFeatureExtractor",
    "VGGFeatureExtractor",
    "FeatureExtractor",
    "compute_gram_matrix",
    "normalize_features_for_loss",
]

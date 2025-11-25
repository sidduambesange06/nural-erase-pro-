"""
Perceptual Feature Extractor for Style and Perceptual Losses

Lightweight VGG-style network trained from scratch (no pretrained weights).
Extracts multi-scale features for computing perceptual and style losses.

Architecture: 5 convolutional blocks similar to VGG but shallower.
Returns feature maps at multiple scales (relu1_2, relu2_2, relu3_3).
"""

import torch
import torch.nn as nn
from typing import Dict
from collections import OrderedDict


class PerceptualFeatureExtractor(nn.Module):
    """
    VGG-style feature extractor for perceptual and style losses.
    
    Trained from scratch alongside the generator. Extracts features at
    multiple scales to capture both low-level and high-level image statistics.
    
    Architecture:
        Block 1: Conv(3->64) + Conv(64->64) + MaxPool
        Block 2: Conv(64->128) + Conv(128->128) + MaxPool
        Block 3: Conv(128->256) + Conv(256->256) + Conv(256->256) + MaxPool
        Block 4: Conv(256->512) + Conv(512->512) + Conv(512->512) + MaxPool
        Block 5: Conv(512->512) + Conv(512->512) + Conv(512->512) + MaxPool
    
    Feature extraction points:
        - relu1_2: After 2nd conv in block 1 (low-level features)
        - relu2_2: After 2nd conv in block 2 (mid-level features)
        - relu3_3: After 3rd conv in block 3 (high-level features)
    
    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        feature_layers: List of layer names to extract features from
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        feature_layers: list = ["relu1_2", "relu2_2", "relu3_3"],
    ):
        super(PerceptualFeatureExtractor, self).__init__()
        
        self.in_channels = in_channels
        self.feature_layers = feature_layers
        
        # Build the network with named layers for easy feature extraction
        self.features = nn.ModuleDict()
        
        # ============ Block 1 ============
        self.features['conv1_1'] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.features['relu1_1'] = nn.ReLU(inplace=False)
        self.features['conv1_2'] = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.features['relu1_2'] = nn.ReLU(inplace=False)
        self.features['pool1'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============ Block 2 ============
        self.features['conv2_1'] = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.features['relu2_1'] = nn.ReLU(inplace=False)
        self.features['conv2_2'] = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.features['relu2_2'] = nn.ReLU(inplace=False)
        self.features['pool2'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============ Block 3 ============
        self.features['conv3_1'] = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.features['relu3_1'] = nn.ReLU(inplace=False)
        self.features['conv3_2'] = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.features['relu3_2'] = nn.ReLU(inplace=False)
        self.features['conv3_3'] = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.features['relu3_3'] = nn.ReLU(inplace=False)
        self.features['pool3'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============ Block 4 (Optional - not used for feature extraction by default) ============
        self.features['conv4_1'] = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.features['relu4_1'] = nn.ReLU(inplace=False)
        self.features['conv4_2'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.features['relu4_2'] = nn.ReLU(inplace=False)
        self.features['conv4_3'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.features['relu4_3'] = nn.ReLU(inplace=False)
        self.features['pool4'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ============ Block 5 (Optional - not used for feature extraction by default) ============
        self.features['conv5_1'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.features['relu5_1'] = nn.ReLU(inplace=False)
        self.features['conv5_2'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.features['relu5_2'] = nn.ReLU(inplace=False)
        self.features['conv5_3'] = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.features['relu5_3'] = nn.ReLU(inplace=False)
        self.features['pool5'] = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Define the forward order of layers
        self.layer_names = [
            'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1',
            'conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2',
            'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'pool3',
            'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'pool4',
            'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3', 'pool5',
        ]
        
        # Initialize weights from scratch
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize all convolutional layers using Kaiming (He) initialization."""
        for name, module in self.features.items():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features from input image.
        
        Args:
            x: Input image (B, 3, H, W) - should be normalized to [0, 1] or [-1, 1]
        
        Returns:
            Dictionary of feature maps at specified layers
            Example: {'relu1_2': tensor, 'relu2_2': tensor, 'relu3_3': tensor}
        """
        features = {}
        
        # Forward through network, extracting features at specified layers
        for layer_name in self.layer_names:
            x = self.features[layer_name](x)
            
            # Store feature if it's in the extraction list
            if layer_name in self.feature_layers:
                features[layer_name] = x
            
            # Early exit if we've collected all requested features
            if len(features) == len(self.feature_layers):
                break
        
        return features
    
    def get_feature_channels(self) -> Dict[str, int]:
        """
        Get the number of channels for each feature layer.
        
        Returns:
            Dictionary mapping layer names to channel counts
        """
        channel_map = {
            'relu1_1': 64, 'relu1_2': 64,
            'relu2_1': 128, 'relu2_2': 128,
            'relu3_1': 256, 'relu3_2': 256, 'relu3_3': 256,
            'relu4_1': 512, 'relu4_2': 512, 'relu4_3': 512,
            'relu5_1': 512, 'relu5_2': 512, 'relu5_3': 512,
        }
        return {layer: channel_map[layer] for layer in self.feature_layers}


def compute_gram_matrix(features: torch.Tensor) -> torch.Tensor:
    """
    Compute Gram matrix for style loss.
    
    The Gram matrix captures style information by computing correlations
    between different feature channels.
    
    Args:
        features: Feature tensor (B, C, H, W)
    
    Returns:
        Gram matrix (B, C, C) - normalized by spatial dimensions
    """
    B, C, H, W = features.shape
    
    # Reshape features to (B, C, H*W)
    features_reshaped = features.view(B, C, H * W)
    
    # Compute Gram matrix: features @ features^T
    # Result shape: (B, C, C)
    gram = torch.bmm(features_reshaped, features_reshaped.transpose(1, 2))
    
    # Normalize by number of spatial locations
    gram = gram / (H * W)
    
    return gram


def normalize_features_for_loss(
    features: torch.Tensor,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """
    Normalize features for perceptual loss computation.
    
    If input images are in [-1, 1], convert to [0, 1] and apply ImageNet normalization.
    This helps stabilize training even though we're not using pretrained weights.
    
    Args:
        features: Input tensor (B, C, H, W)
        mean: Mean values for normalization
        std: Std values for normalization
    
    Returns:
        Normalized tensor
    """
    # Convert from [-1, 1] to [0, 1] if needed
    if features.min() < 0:
        features = (features + 1) / 2
    
    # Apply normalization
    mean = torch.tensor(mean, device=features.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=features.device).view(1, 3, 1, 1)
    
    normalized = (features - mean) / std
    
    return normalized


# Alias for backward compatibility
VGGFeatureExtractor = PerceptualFeatureExtractor

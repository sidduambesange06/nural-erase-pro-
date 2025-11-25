"""
Multi-Scale PatchGAN Discriminators with Spectral Normalization

Implements two discriminators:
1. GlobalDiscriminator: Evaluates entire image coherence (256x256 -> 30x30)
2. LocalDiscriminator: Evaluates inpainted region quality (cropped -> 16x16)

Both use spectral normalization for training stability.
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from typing import Tuple


class GlobalDiscriminator(nn.Module):
    """
    Global Discriminator for evaluating entire image coherence.
    
    Takes full 256x256 image and outputs 30x30 patch predictions.
    Uses 5 convolutional layers with spectral normalization.
    
    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        channels: List of channel numbers for each layer
        use_spectral_norm: Whether to apply spectral normalization
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        channels: list = [64, 128, 256, 512, 512],
        use_spectral_norm: bool = True,
    ):
        super(GlobalDiscriminator, self).__init__()
        
        self.in_channels = in_channels
        self.channels = channels
        self.use_spectral_norm = use_spectral_norm
        
        # Build discriminator layers
        layers = []
        
        # Layer 1: 3 -> 64, stride 2
        layers.append(
            self._make_layer(in_channels, channels[0], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 2: 64 -> 128, stride 2
        layers.append(
            self._make_layer(channels[0], channels[1], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 3: 128 -> 256, stride 2
        layers.append(
            self._make_layer(channels[1], channels[2], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 4: 256 -> 512, stride 2
        layers.append(
            self._make_layer(channels[2], channels[3], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 5: 512 -> 512, stride 1 (no downsampling)
        layers.append(
            self._make_layer(channels[3], channels[4], kernel_size=4, stride=1, padding=1)
        )
        
        self.model = nn.Sequential(*layers)
        
        # Final output layer: 512 -> 1 (real/fake prediction per patch)
        final_conv = nn.Conv2d(channels[4], 1, kernel_size=4, stride=1, padding=1)
        if use_spectral_norm:
            final_conv = spectral_norm(final_conv)
        self.output = final_conv
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_layer(
        self, in_ch: int, out_ch: int, kernel_size: int, stride: int, padding: int
    ) -> nn.Sequential:
        """Create a discriminator layer with Conv + LeakyReLU."""
        conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        
        if self.use_spectral_norm:
            conv = spectral_norm(conv)
        
        return nn.Sequential(
            conv,
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def _initialize_weights(self):
        """Initialize network weights for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Use normal initialization with small std for discriminator
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through global discriminator.
        
        Args:
            x: Input image (B, 3, 256, 256)
        
        Returns:
            Patch predictions (B, 1, 30, 30) - real/fake for each patch
        """
        features = self.model(x)
        output = self.output(features)
        return output


class LocalDiscriminator(nn.Module):
    """
    Local Discriminator for evaluating inpainted region quality.
    
    Takes cropped region around mask and outputs 16x16 patch predictions.
    Uses 4 convolutional layers with spectral normalization.
    
    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        channels: List of channel numbers for each layer
        use_spectral_norm: Whether to apply spectral normalization
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        channels: list = [64, 128, 256, 512],
        use_spectral_norm: bool = True,
    ):
        super(LocalDiscriminator, self).__init__()
        
        self.in_channels = in_channels
        self.channels = channels
        self.use_spectral_norm = use_spectral_norm
        
        # Build discriminator layers
        layers = []
        
        # Layer 1: 3 -> 64, stride 2
        layers.append(
            self._make_layer(in_channels, channels[0], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 2: 64 -> 128, stride 2
        layers.append(
            self._make_layer(channels[0], channels[1], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 3: 128 -> 256, stride 2
        layers.append(
            self._make_layer(channels[1], channels[2], kernel_size=4, stride=2, padding=1)
        )
        
        # Layer 4: 256 -> 512, stride 2
        layers.append(
            self._make_layer(channels[2], channels[3], kernel_size=4, stride=2, padding=1)
        )
        
        self.model = nn.Sequential(*layers)
        
        # Final output layer: 512 -> 1 (real/fake prediction per patch)
        final_conv = nn.Conv2d(channels[3], 1, kernel_size=4, stride=1, padding=1)
        if use_spectral_norm:
            final_conv = spectral_norm(final_conv)
        self.output = final_conv
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_layer(
        self, in_ch: int, out_ch: int, kernel_size: int, stride: int, padding: int
    ) -> nn.Sequential:
        """Create a discriminator layer with Conv + LeakyReLU."""
        conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        
        if self.use_spectral_norm:
            conv = spectral_norm(conv)
        
        return nn.Sequential(
            conv,
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def _initialize_weights(self):
        """Initialize network weights for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Use normal initialization with small std for discriminator
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through local discriminator.
        
        Args:
            x: Cropped image region (B, 3, H, W) - typically around masked area
        
        Returns:
            Patch predictions (B, 1, 16, 16) - real/fake for each patch
        """
        features = self.model(x)
        output = self.output(features)
        return output


def crop_local_region(
    image: torch.Tensor,
    mask: torch.Tensor,
    crop_size: int = 128,
    margin: int = 16,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """
    Crop a local region around the masked area for local discriminator.
    
    Args:
        image: Full image (B, C, H, W)
        mask: Binary mask (B, 1, H, W)
        crop_size: Size of the crop (default: 128)
        margin: Additional margin around mask (default: 16)
    
    Returns:
        cropped_image: Cropped region (B, C, crop_size, crop_size)
        bbox: Bounding box coordinates (x1, y1, x2, y2)
    """
    B, C, H, W = image.shape
    
    # Find bounding box of masked region
    # Sum across batch and channel dimensions
    mask_sum = mask.sum(dim=1, keepdim=True)  # (B, 1, H, W)
    
    # Find non-zero coordinates
    nonzero = torch.nonzero(mask_sum[0, 0])  # Get first batch item
    
    if len(nonzero) == 0:
        # No mask, return center crop
        y1 = (H - crop_size) // 2
        x1 = (W - crop_size) // 2
        y2 = y1 + crop_size
        x2 = x1 + crop_size
    else:
        # Get bounding box with margin
        y_min = max(0, nonzero[:, 0].min().item() - margin)
        y_max = min(H, nonzero[:, 0].max().item() + margin)
        x_min = max(0, nonzero[:, 1].min().item() - margin)
        x_max = min(W, nonzero[:, 1].max().item() + margin)
        
        # Calculate center of bounding box
        center_y = (y_min + y_max) // 2
        center_x = (x_min + x_max) // 2
        
        # Create crop centered on mask
        y1 = max(0, center_y - crop_size // 2)
        x1 = max(0, center_x - crop_size // 2)
        y2 = min(H, y1 + crop_size)
        x2 = min(W, x1 + crop_size)
        
        # Adjust if crop goes out of bounds
        if y2 - y1 < crop_size:
            y1 = max(0, y2 - crop_size)
        if x2 - x1 < crop_size:
            x1 = max(0, x2 - crop_size)
    
    # Crop the image
    cropped = image[:, :, y1:y2, x1:x2]
    
    # Resize to exact crop_size if needed
    if cropped.shape[2] != crop_size or cropped.shape[3] != crop_size:
        cropped = torch.nn.functional.interpolate(
            cropped, size=(crop_size, crop_size), mode='bilinear', align_corners=False
        )
    
    return cropped, (x1, y1, x2, y2)


class MultiScaleDiscriminator(nn.Module):
    """
    Wrapper combining Global and Local discriminators.
    
    Provides a unified interface for training with both discriminators.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        use_spectral_norm: bool = True,
    ):
        super(MultiScaleDiscriminator, self).__init__()
        
        self.global_disc = GlobalDiscriminator(
            in_channels=in_channels,
            use_spectral_norm=use_spectral_norm
        )
        
        self.local_disc = LocalDiscriminator(
            in_channels=in_channels,
            use_spectral_norm=use_spectral_norm
        )
    
    def forward(
        self,
        image: torch.Tensor,
        mask: torch.Tensor = None,
        return_local: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both discriminators.
        
        Args:
            image: Input image (B, 3, H, W)
            mask: Binary mask for local cropping (B, 1, H, W)
            return_local: Whether to compute local discriminator output
        
        Returns:
            global_output: Global discriminator predictions (B, 1, 30, 30)
            local_output: Local discriminator predictions (B, 1, 16, 16) or None
        """
        # Global discriminator on full image
        global_output = self.global_disc(image)
        
        # Local discriminator on cropped region
        local_output = None
        if return_local and mask is not None:
            cropped_image, _ = crop_local_region(image, mask)
            local_output = self.local_disc(cropped_image)
        
        return global_output, local_output

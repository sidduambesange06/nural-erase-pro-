"""
Partial Convolution U-Net Generator

4-level encoder-decoder architecture with:
- Partial Convolution layers for handling masked regions
- Attention gates at skip connections
- Instance normalization for style consistency
- Multi-scale feature extraction for perceptual loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from src.models.partial_conv import PartialConv2d


class AttentionGate(nn.Module):
    """
    Attention gate for skip connections.
    
    Learns to focus on relevant features from encoder when combining
    with decoder features. Helps the network decide which encoder features
    are important for reconstruction.
    
    Args:
        F_g: Number of channels in gating signal (from decoder)
        F_l: Number of channels in skip connection (from encoder)
        F_int: Number of intermediate channels
    """
    
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super(AttentionGate, self).__init__()
        
        # Transform gating signal (decoder features)
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int)
        )
        
        # Transform skip connection (encoder features)
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int)
        )
        
        # Combine and produce attention coefficients
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g: Gating signal from decoder (B, F_g, H, W)
            x: Skip connection from encoder (B, F_l, H, W)
        
        Returns:
            Attention-weighted encoder features (B, F_l, H, W)
        """
        # Transform both inputs
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        # Combine with ReLU activation
        psi = self.relu(g1 + x1)
        
        # Generate attention coefficients
        psi = self.psi(psi)
        
        # Apply attention to encoder features
        return x * psi


class PartialConvUNet(nn.Module):
    """
    Partial Convolution U-Net for image inpainting.
    
    Architecture:
    - 4-level encoder with Partial Convolutions
    - 4-level decoder with upsampling
    - Attention gates at skip connections
    - Instance normalization throughout
    - Tanh output activation for [-1, 1] range
    
    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        out_channels: Number of output channels (default: 3 for RGB)
        encoder_channels: List of channel numbers for encoder levels
        use_attention: Whether to use attention gates (default: True)
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        encoder_channels: list = [64, 128, 256, 512],
        use_attention: bool = True,
    ):
        super(PartialConvUNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.encoder_channels = encoder_channels
        self.decoder_channels = encoder_channels[::-1]  # Reverse for decoder
        self.use_attention = use_attention
        
        # ============ ENCODER ============
        # Level 1: Input -> 64 channels
        self.enc1 = self._make_encoder_block(
            in_channels, encoder_channels[0], kernel_size=7, stride=2, padding=3
        )
        
        # Level 2: 64 -> 128 channels
        self.enc2 = self._make_encoder_block(
            encoder_channels[0], encoder_channels[1], kernel_size=5, stride=2, padding=2
        )
        
        # Level 3: 128 -> 256 channels
        self.enc3 = self._make_encoder_block(
            encoder_channels[1], encoder_channels[2], kernel_size=5, stride=2, padding=2
        )
        
        # Level 4 (Bottleneck): 256 -> 512 channels
        self.enc4 = self._make_encoder_block(
            encoder_channels[2], encoder_channels[3], kernel_size=3, stride=2, padding=1
        )
        
        # ============ ATTENTION GATES ============
        if use_attention:
            # Attention gates: F_g is decoder channels, F_l is encoder channels
            self.att3 = AttentionGate(F_g=encoder_channels[3], F_l=encoder_channels[2], F_int=128)  # 512->256
            self.att2 = AttentionGate(F_g=self.decoder_channels[1], F_l=encoder_channels[1], F_int=64)  # 256->128
            self.att1 = AttentionGate(F_g=self.decoder_channels[2], F_l=encoder_channels[0], F_int=32)  # 128->64
        
        # ============ DECODER ============
        # Level 4: 512 -> 256 channels (with skip from enc3)
        self.dec4 = self._make_decoder_block(
            encoder_channels[3] + encoder_channels[2],  # Concatenated with skip
            self.decoder_channels[1],
            kernel_size=3
        )
        
        # Level 3: 256 -> 128 channels (with skip from enc2)
        self.dec3 = self._make_decoder_block(
            self.decoder_channels[1] + encoder_channels[1],
            self.decoder_channels[2],
            kernel_size=3
        )
        
        # Level 2: 128 -> 64 channels (with skip from enc1)
        self.dec2 = self._make_decoder_block(
            self.decoder_channels[2] + encoder_channels[0],
            self.decoder_channels[3],
            kernel_size=3
        )
        
        # Level 1: 64 -> output channels
        self.dec1 = nn.Sequential(
            PartialConv2d(
                self.decoder_channels[3], out_channels,
                kernel_size=3, stride=1, padding=1
            ),
            nn.Tanh()  # Output in range [-1, 1]
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_encoder_block(
        self, in_ch: int, out_ch: int, kernel_size: int, stride: int, padding: int
    ) -> nn.Sequential:
        """Create an encoder block with PartialConv + InstanceNorm + ReLU."""
        return nn.Sequential(
            PartialConv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True)
        )
    
    def _make_decoder_block(
        self, in_ch: int, out_ch: int, kernel_size: int
    ) -> nn.Sequential:
        """Create a decoder block with PartialConv + InstanceNorm + ReLU."""
        return nn.Sequential(
            PartialConv2d(in_ch, out_ch, kernel_size, stride=1, padding=kernel_size//2),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True)
        )
    
    def _initialize_weights(self):
        """Initialize network weights for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Use He initialization for ReLU activations
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through the network.
        
        Args:
            image: Input image (B, 3, H, W) in range [-1, 1]
            mask: Binary mask (B, 1, H, W) where 1=valid, 0=masked
        
        Returns:
            output: Inpainted image (B, 3, H, W) in range [-1, 1]
            features: Dictionary of intermediate features for perceptual loss
                     Keys: 'enc1', 'enc2', 'enc3', 'enc4', 'dec4', 'dec3', 'dec2'
        """
        features = {}
        
        # ============ ENCODER ============
        # Level 1
        enc1, mask1 = self._forward_encoder_block(self.enc1, image, mask)
        features['enc1'] = enc1
        
        # Level 2
        enc2, mask2 = self._forward_encoder_block(self.enc2, enc1, mask1)
        features['enc2'] = enc2
        
        # Level 3
        enc3, mask3 = self._forward_encoder_block(self.enc3, enc2, mask2)
        features['enc3'] = enc3
        
        # Level 4 (Bottleneck)
        enc4, mask4 = self._forward_encoder_block(self.enc4, enc3, mask3)
        features['enc4'] = enc4
        
        # ============ DECODER ============
        # Level 4: Upsample and concatenate with enc3
        dec4_up = F.interpolate(enc4, size=enc3.shape[2:], mode='nearest')
        mask4_up = F.interpolate(mask4, size=mask3.shape[2:], mode='nearest')
        
        if self.use_attention:
            enc3 = self.att3(dec4_up, enc3)
        
        dec4_cat = torch.cat([dec4_up, enc3], dim=1)
        dec4, mask_dec4 = self._forward_decoder_block(self.dec4, dec4_cat, mask4_up)
        features['dec4'] = dec4
        
        # Level 3: Upsample and concatenate with enc2
        dec3_up = F.interpolate(dec4, size=enc2.shape[2:], mode='nearest')
        mask_dec4_up = F.interpolate(mask_dec4, size=mask2.shape[2:], mode='nearest')
        
        if self.use_attention:
            enc2 = self.att2(dec3_up, enc2)
        
        dec3_cat = torch.cat([dec3_up, enc2], dim=1)
        dec3, mask_dec3 = self._forward_decoder_block(self.dec3, dec3_cat, mask_dec4_up)
        features['dec3'] = dec3
        
        # Level 2: Upsample and concatenate with enc1
        dec2_up = F.interpolate(dec3, size=enc1.shape[2:], mode='nearest')
        mask_dec3_up = F.interpolate(mask_dec3, size=mask1.shape[2:], mode='nearest')
        
        if self.use_attention:
            enc1 = self.att1(dec2_up, enc1)
        
        dec2_cat = torch.cat([dec2_up, enc1], dim=1)
        dec2, mask_dec2 = self._forward_decoder_block(self.dec2, dec2_cat, mask_dec3_up)
        features['dec2'] = dec2
        
        # Level 1: Final output layer
        dec1_up = F.interpolate(dec2, size=image.shape[2:], mode='nearest')
        mask_dec2_up = F.interpolate(mask_dec2, size=mask.shape[2:], mode='nearest')
        
        # Final convolution with Tanh
        output, _ = self.dec1[0](dec1_up, mask_dec2_up)  # PartialConv
        output = self.dec1[1](output)  # Tanh
        
        return output, features
    
    def _forward_encoder_block(
        self, block: nn.Sequential, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward through encoder block handling PartialConv and other layers."""
        for layer in block:
            if isinstance(layer, PartialConv2d):
                x, mask = layer(x, mask)
            else:
                x = layer(x)
        return x, mask
    
    def _forward_decoder_block(
        self, block: nn.Sequential, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward through decoder block handling PartialConv and other layers."""
        for layer in block:
            if isinstance(layer, PartialConv2d):
                x, mask = layer(x, mask)
            else:
                x = layer(x)
        return x, mask


# Alias for backward compatibility
Generator = PartialConvUNet

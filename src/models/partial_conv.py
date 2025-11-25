"""
Partial Convolution Layer with Automatic Mask Update

Implements the partial convolution operation where the convolution is masked
and re-normalized based on valid (unmasked) pixels. The mask is automatically
updated to reflect which output pixels have valid information.

Reference: "Image Inpainting for Irregular Holes Using Partial Convolutions"
Liu et al., ECCV 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PartialConv2d(nn.Module):
    """
    Partial Convolution layer with automatic mask update mechanism.
    
    The layer performs masked convolution where only valid (unmasked) pixels
    contribute to the output. The mask is updated automatically based on
    whether each output position has at least one valid input.
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int or tuple): Size of the convolving kernel
        stride (int or tuple, optional): Stride of the convolution. Default: 1
        padding (int or tuple, optional): Zero-padding added to both sides. Default: 0
        dilation (int or tuple, optional): Spacing between kernel elements. Default: 1
        groups (int, optional): Number of blocked connections. Default: 1
        bias (bool, optional): If True, adds a learnable bias. Default: True
        multi_channel (bool, optional): If True, mask has same channels as input. Default: False
        return_mask (bool, optional): If True, returns updated mask. Default: True
    
    Forward:
        input: Tensor of shape (B, C, H, W)
        mask: Tensor of shape (B, 1, H, W) or (B, C, H, W) if multi_channel=True
              Values should be 0 (masked) or 1 (valid)
        
        Returns:
            output: Tensor of shape (B, out_channels, H', W')
            mask_out: Updated mask of shape (B, 1, H', W')
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        multi_channel: bool = False,
        return_mask: bool = True,
    ):
        super(PartialConv2d, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.multi_channel = multi_channel
        self.return_mask = return_mask
        
        # Main convolution for features
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,  # Bias is added separately after normalization
        )
        
        # Bias parameter (added after mask normalization)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        
        # Register buffer for mask convolution (fixed weights of 1s)
        # This computes the sum of valid pixels in each receptive field
        self.register_buffer(
            "mask_weight",
            torch.ones(1, 1, kernel_size, kernel_size)
        )
        
        # Initialize weights using He initialization (good for ReLU)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize convolution weights using He (Kaiming) initialization."""
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="relu")
    
    def forward(
        self, 
        input: torch.Tensor, 
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with automatic mask update.
        
        Args:
            input: Input tensor (B, C, H, W)
            mask: Binary mask (B, 1, H, W) where 1=valid, 0=masked
        
        Returns:
            output: Convolved and normalized output (B, out_channels, H', W')
            mask_out: Updated mask (B, 1, H', W')
        """
        # Ensure mask is binary (0 or 1)
        mask = mask.float()
        
        # Apply mask to input (zero out masked regions)
        masked_input = input * mask
        
        # Compute masked convolution
        # This gives us the sum of valid pixels weighted by conv weights
        conv_output = self.conv(masked_input)
        
        # Compute mask ratio for normalization
        # This tells us how many valid pixels contributed to each output position
        if self.multi_channel and mask.shape[1] == self.in_channels:
            # Multi-channel mask: convolve each channel separately
            mask_ratio = F.conv2d(
                mask,
                self.mask_weight.expand(self.in_channels, 1, -1, -1),
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.in_channels,
            )
        else:
            # Single-channel mask: convolve once
            if mask.shape[1] != 1:
                mask = mask[:, :1, :, :]  # Take first channel only
            
            mask_ratio = F.conv2d(
                mask,
                self.mask_weight,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
            )
        
        # Compute normalization factor
        # kernel_size^2 is the maximum number of pixels in receptive field
        kernel_numel = self.kernel_size * self.kernel_size
        normalization = kernel_numel / (mask_ratio + 1e-8)  # Avoid division by zero
        
        # Normalize output: scale by ratio of total pixels to valid pixels
        # This compensates for the reduced number of valid inputs
        # Clamp normalization to prevent extreme values
        normalization = torch.clamp(normalization, max=10.0)
        output = conv_output * normalization
        
        # Update mask: output is valid if at least one input pixel was valid
        # mask_ratio > 0 means at least one valid pixel in receptive field
        mask_out = (mask_ratio > 0).float()
        
        # Add bias if present
        if self.bias is not None:
            # Reshape bias for broadcasting: (1, C, 1, 1)
            bias_view = self.bias.view(1, self.out_channels, 1, 1)
            output = output + bias_view
        
        # Clamp output to prevent NaN propagation
        output = torch.clamp(output, min=-10.0, max=10.0)
        
        if self.return_mask:
            return output, mask_out
        else:
            return output
    
    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"multi_channel={self.multi_channel}"
        )

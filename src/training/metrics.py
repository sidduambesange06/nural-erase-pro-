"""
Evaluation Metrics for Image Inpainting

Implements:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- FID (Fréchet Inception Distance)
"""

import torch
import numpy as np
from typing import Tuple
from src.training.losses import SSIMLoss


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """
    Compute Peak Signal-to-Noise Ratio.
    
    Args:
        pred: Predicted image (B, C, H, W)
        target: Target image (B, C, H, W)
        max_val: Maximum possible pixel value (1.0 for normalized, 255 for uint8)
    
    Returns:
        PSNR in dB
    """
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr.item()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute Structural Similarity Index.
    
    Args:
        pred: Predicted image (B, 3, H, W)
        target: Target image (B, 3, H, W)
    
    Returns:
        SSIM value (0 to 1, higher is better)
    """
    ssim_loss = SSIMLoss()
    ssim_loss_value = ssim_loss(pred, target)
    ssim_value = 1 - ssim_loss_value.item()
    return ssim_value


def compute_fid(
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
    eps: float = 1e-6
) -> float:
    """
    Compute Fréchet Inception Distance using custom features.
    
    FID measures the distance between distributions of real and generated images
    in feature space.
    
    Args:
        real_features: Features from real images (N, D)
        fake_features: Features from generated images (N, D)
        eps: Small value for numerical stability
    
    Returns:
        FID score (lower is better), or -1.0 if computation fails
    """
    try:
        # Check for NaN or Inf
        if torch.isnan(real_features).any() or torch.isnan(fake_features).any():
            return -1.0
        if torch.isinf(real_features).any() or torch.isinf(fake_features).any():
            return -1.0
        
        # Compute mean and covariance
        mu_real = real_features.mean(dim=0)
        mu_fake = fake_features.mean(dim=0)
        
        sigma_real = torch_cov(real_features)
        sigma_fake = torch_cov(fake_features)
        
        # Add regularization for numerical stability
        sigma_real = sigma_real + eps * torch.eye(sigma_real.size(0), device=sigma_real.device)
        sigma_fake = sigma_fake + eps * torch.eye(sigma_fake.size(0), device=sigma_fake.device)
        
        # Compute FID
        diff = mu_real - mu_fake
        
        # Compute matrix product and square root
        product = sigma_real @ sigma_fake
        covmean = matrix_sqrt(product, eps=eps)
        
        fid = (diff @ diff) + torch.trace(sigma_real + sigma_fake - 2 * covmean)
        
        # Check for valid result
        if torch.isnan(fid) or torch.isinf(fid):
            return -1.0
        
        return max(0.0, fid.item())  # FID should be non-negative
    
    except Exception as e:
        # If any error occurs, return -1.0 to indicate failure
        print(f"Warning: FID computation failed: {e}")
        return -1.0


def torch_cov(tensor: torch.Tensor) -> torch.Tensor:
    """Compute covariance matrix."""
    mean = tensor.mean(dim=0, keepdim=True)
    centered = tensor - mean
    cov = (centered.T @ centered) / (tensor.shape[0] - 1)
    return cov


def matrix_sqrt(matrix: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute matrix square root using eigendecomposition with numerical stability.
    
    Args:
        matrix: Symmetric positive semi-definite matrix
        eps: Small value for numerical stability
    
    Returns:
        Matrix square root
    """
    # Add small diagonal for numerical stability
    matrix = matrix + eps * torch.eye(matrix.size(0), device=matrix.device)
    
    try:
        # Try standard eigendecomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    except RuntimeError:
        # If it fails, return identity scaled by trace
        return torch.eye(matrix.size(0), device=matrix.device) * torch.sqrt(torch.trace(matrix) / matrix.size(0))
    
    # Clamp negative eigenvalues to zero
    eigenvalues = torch.clamp(eigenvalues, min=0)
    sqrt_eigenvalues = torch.sqrt(eigenvalues + eps)
    
    return eigenvectors @ torch.diag(sqrt_eigenvalues) @ eigenvectors.T


class MetricsCalculator:
    """Helper class to compute multiple metrics efficiently."""
    
    def __init__(self, feature_extractor=None):
        """
        Args:
            feature_extractor: Optional feature extractor for FID computation
        """
        self.feature_extractor = feature_extractor
    
    def compute_all_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None
    ) -> dict:
        """
        Compute all metrics for a batch of images.
        
        Args:
            pred: Predicted images (B, C, H, W)
            target: Ground truth images (B, C, H, W)
            mask: Optional mask (B, 1, H, W)
        
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # PSNR
        psnr_values = []
        for i in range(pred.size(0)):
            pred_i = pred[i:i+1]
            target_i = target[i:i+1]
            psnr = compute_psnr(pred_i, target_i)
            psnr_values.append(psnr)
        metrics['psnr'] = np.mean(psnr_values)
        
        # SSIM
        ssim_values = []
        for i in range(pred.size(0)):
            pred_i = pred[i:i+1]
            target_i = target[i:i+1]
            ssim = compute_ssim(pred_i, target_i)
            ssim_values.append(ssim)
        metrics['ssim'] = np.mean(ssim_values)
        
        # FID (if feature extractor is available)
        if self.feature_extractor is not None:
            try:
                with torch.no_grad():
                    real_features = self.feature_extractor(target)
                    fake_features = self.feature_extractor(pred)
                    
                    # Use features from last layer and flatten
                    if isinstance(real_features, dict):
                        # Get the last feature layer
                        last_layer = list(real_features.keys())[-1]
                        real_features = real_features[last_layer]
                        fake_features = fake_features[last_layer]
                    
                    # Global average pooling
                    real_features = torch.nn.functional.adaptive_avg_pool2d(real_features, (1, 1))
                    fake_features = torch.nn.functional.adaptive_avg_pool2d(fake_features, (1, 1))
                    
                    # Flatten
                    real_features = real_features.view(real_features.size(0), -1)
                    fake_features = fake_features.view(fake_features.size(0), -1)
                    
                    fid = compute_fid(real_features, fake_features)
                    if fid >= 0:  # Only add if computation succeeded
                        metrics['fid'] = fid
            except Exception as e:
                print(f"Warning: FID computation skipped due to error: {e}")
        
        return metrics

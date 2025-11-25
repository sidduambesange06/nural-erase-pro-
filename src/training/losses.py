"""
Loss Functions for Image Inpainting

All losses implemented from scratch:
- L1 Reconstruction Loss
- SSIM (Structural Similarity Index) Loss
- Perceptual Loss (using custom feature extractor)
- Style Loss (Gram matrix difference)
- Total Variation Loss (smoothness)
- Adversarial Loss (LSGAN or Hinge)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from src.models.feature_extractor import compute_gram_matrix, PerceptualFeatureExtractor


class L1Loss(nn.Module):
    """Simple L1 (Mean Absolute Error) loss."""
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred, target)


class SSIMLoss(nn.Module):
    """
    Structural Similarity Index (SSIM) Loss.
    
    Measures structural similarity between images. Returns 1 - SSIM so that
    lower values indicate better similarity (for minimization).
    
    Args:
        window_size: Size of the Gaussian window (default: 11)
        sigma: Standard deviation of Gaussian (default: 1.5)
    """
    
    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.channel = 3
        self.window = self._create_window(window_size, sigma, self.channel)
    
    def _gaussian(self, window_size: int, sigma: float) -> torch.Tensor:
        """Create 1D Gaussian kernel."""
        gauss = torch.tensor([
            torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()
    
    def _create_window(self, window_size: int, sigma: float, channel: int) -> torch.Tensor:
        """Create 2D Gaussian window."""
        _1D_window = self._gaussian(window_size, sigma).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def _ssim(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        window: torch.Tensor,
        window_size: int,
    ) -> torch.Tensor:
        """Compute SSIM between two images."""
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=self.channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=self.channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=self.channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return ssim_map.mean()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute SSIM loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
        
        Returns:
            SSIM loss (1 - SSIM for minimization)
        """
        if self.window.device != pred.device:
            self.window = self.window.to(pred.device)
        
        ssim_value = self._ssim(pred, target, self.window, self.window_size)
        return 1 - ssim_value


class PerceptualLoss(nn.Module):
    """
    Perceptual Loss using custom feature extractor.
    
    Computes L2 distance between feature representations of predicted
    and target images at multiple scales.
    
    Args:
        feature_extractor: Feature extraction network
        feature_layers: List of layer names to extract features from
        weights: Weights for each feature layer (optional)
    """
    
    def __init__(
        self,
        feature_extractor: nn.Module,
        feature_layers: list = ["relu1_2", "relu2_2", "relu3_3"],
        weights: list = None,
    ):
        super(PerceptualLoss, self).__init__()
        self.feature_extractor = feature_extractor
        self.feature_layers = feature_layers
        
        if weights is None:
            weights = [1.0] * len(feature_layers)
        self.weights = weights
        
        # Freeze feature extractor during training
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
        
        Returns:
            Perceptual loss (weighted sum of L2 distances)
        """
        # Extract features
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        
        # Compute L2 distance for each layer
        loss = 0.0
        for layer, weight in zip(self.feature_layers, self.weights):
            pred_feat = pred_features[layer]
            target_feat = target_features[layer]
            loss += weight * F.mse_loss(pred_feat, target_feat)
        
        return loss


class StyleLoss(nn.Module):
    """
    Style Loss using Gram matrices.
    
    Computes difference between Gram matrices of feature representations.
    Captures texture and style information.
    
    Args:
        feature_extractor: Feature extraction network
        feature_layers: List of layer names to extract features from
        weights: Weights for each feature layer (optional)
    """
    
    def __init__(
        self,
        feature_extractor: nn.Module,
        feature_layers: list = ["relu1_2", "relu2_2", "relu3_3"],
        weights: list = None,
    ):
        super(StyleLoss, self).__init__()
        self.feature_extractor = feature_extractor
        self.feature_layers = feature_layers
        
        if weights is None:
            weights = [1.0] * len(feature_layers)
        self.weights = weights
        
        # Freeze feature extractor
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute style loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
        
        Returns:
            Style loss (weighted sum of Gram matrix differences)
        """
        # Extract features
        pred_features = self.feature_extractor(pred)
        target_features = self.feature_extractor(target)
        
        # Compute Gram matrix difference for each layer
        loss = 0.0
        for layer, weight in zip(self.feature_layers, self.weights):
            pred_feat = pred_features[layer]
            target_feat = target_features[layer]
            
            # Compute Gram matrices
            pred_gram = compute_gram_matrix(pred_feat)
            target_gram = compute_gram_matrix(target_feat)
            
            # L2 distance between Gram matrices
            loss += weight * F.mse_loss(pred_gram, target_gram)
        
        return loss


class TotalVariationLoss(nn.Module):
    """
    Total Variation Loss for smoothness.
    
    Penalizes pixel-wise gradients to encourage smooth outputs.
    Helps reduce artifacts and noise.
    """
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute total variation loss.
        
        Args:
            x: Input image (B, C, H, W)
        
        Returns:
            TV loss (sum of absolute gradients)
        """
        # Compute horizontal and vertical gradients
        h_tv = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        w_tv = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        
        # Sum and average
        return h_tv.mean() + w_tv.mean()


class AdversarialLoss(nn.Module):
    """
    Adversarial Loss for GAN training.
    
    Supports LSGAN (Least Squares GAN) and Hinge loss variants.
    
    Args:
        loss_type: Type of adversarial loss ('lsgan' or 'hinge')
    """
    
    def __init__(self, loss_type: str = "lsgan"):
        super(AdversarialLoss, self).__init__()
        self.loss_type = loss_type.lower()
        
        if self.loss_type not in ["lsgan", "hinge"]:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
        self,
        disc_pred: torch.Tensor,
        is_real: bool,
        is_disc: bool = False,
    ) -> torch.Tensor:
        """
        Compute adversarial loss.
        
        Args:
            disc_pred: Discriminator predictions
            is_real: Whether the input is real (True) or fake (False)
            is_disc: Whether computing loss for discriminator (True) or generator (False)
        
        Returns:
            Adversarial loss
        """
        if self.loss_type == "lsgan":
            if is_real:
                target = torch.ones_like(disc_pred)
            else:
                target = torch.zeros_like(disc_pred)
            loss = F.mse_loss(disc_pred, target)
        
        elif self.loss_type == "hinge":
            if is_disc:
                if is_real:
                    loss = F.relu(1.0 - disc_pred).mean()
                else:
                    loss = F.relu(1.0 + disc_pred).mean()
            else:
                # Generator loss
                loss = -disc_pred.mean()
        
        return loss


class InpaintingLoss(nn.Module):
    """
    Combined loss for image inpainting.
    
    Combines all loss components with configurable weights:
    - L1 reconstruction loss
    - SSIM loss
    - Perceptual loss
    - Style loss
    - Total variation loss
    - Adversarial loss
    
    Args:
        feature_extractor: Feature extraction network for perceptual/style losses
        l1_weight: Weight for L1 loss
        ssim_weight: Weight for SSIM loss
        perceptual_weight: Weight for perceptual loss
        style_weight: Weight for style loss
        tv_weight: Weight for total variation loss
        gan_weight: Weight for adversarial loss
    """
    
    def __init__(
        self,
        feature_extractor: nn.Module,
        l1_weight: float = 1.0,
        ssim_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        style_weight: float = 120.0,
        tv_weight: float = 0.1,
        gan_weight: float = 0.1,
    ):
        super(InpaintingLoss, self).__init__()
        
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.tv_weight = tv_weight
        self.gan_weight = gan_weight
        
        # Initialize loss components
        self.l1_loss = L1Loss()
        self.ssim_loss = SSIMLoss()
        self.perceptual_loss = PerceptualLoss(feature_extractor)
        self.style_loss = StyleLoss(feature_extractor)
        self.tv_loss = TotalVariationLoss()
        self.adv_loss = AdversarialLoss(loss_type="lsgan")
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        disc_pred_global: torch.Tensor = None,
        disc_pred_local: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total inpainting loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            disc_pred_global: Global discriminator predictions (optional)
            disc_pred_local: Local discriminator predictions (optional)
        
        Returns:
            total_loss: Combined weighted loss
            loss_dict: Dictionary of individual loss components
        """
        loss_dict = {}
        
        # L1 loss
        l1 = self.l1_loss(pred, target)
        loss_dict["l1"] = l1.item()
        
        # SSIM loss
        ssim = self.ssim_loss(pred, target)
        loss_dict["ssim"] = ssim.item()
        
        # Perceptual loss
        perceptual = self.perceptual_loss(pred, target)
        loss_dict["perceptual"] = perceptual.item()
        
        # Style loss
        style = self.style_loss(pred, target)
        loss_dict["style"] = style.item()
        
        # Total variation loss
        tv = self.tv_loss(pred)
        loss_dict["tv"] = tv.item()
        
        # Adversarial loss
        adv = 0.0
        if disc_pred_global is not None:
            adv += self.adv_loss(disc_pred_global, is_real=True, is_disc=False)
        if disc_pred_local is not None:
            adv += self.adv_loss(disc_pred_local, is_real=True, is_disc=False)
        if disc_pred_global is not None or disc_pred_local is not None:
            loss_dict["adversarial"] = adv.item() if isinstance(adv, torch.Tensor) else adv
        
        # Combine all losses
        total_loss = (
            self.l1_weight * l1 +
            self.ssim_weight * ssim +
            self.perceptual_weight * perceptual +
            self.style_weight * style +
            self.tv_weight * tv +
            self.gan_weight * adv
        )
        
        loss_dict["total"] = total_loss.item()
        
        return total_loss, loss_dict
    
    def compute_discriminator_loss(
        self,
        real_pred: torch.Tensor,
        fake_pred: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute discriminator loss.
        
        Args:
            real_pred: Discriminator predictions for real images
            fake_pred: Discriminator predictions for fake images
        
        Returns:
            total_loss: Combined discriminator loss
            loss_dict: Dictionary of loss components
        """
        loss_dict = {}
        
        # Real loss
        real_loss = self.adv_loss(real_pred, is_real=True, is_disc=True)
        loss_dict["d_real"] = real_loss.item()
        
        # Fake loss
        fake_loss = self.adv_loss(fake_pred, is_real=False, is_disc=True)
        loss_dict["d_fake"] = fake_loss.item()
        
        # Total discriminator loss
        total_loss = (real_loss + fake_loss) * 0.5
        loss_dict["d_total"] = total_loss.item()
        
        return total_loss, loss_dict
    
    def compute_generator_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        masks: torch.Tensor,
        disc_pred_global: torch.Tensor = None,
        disc_pred_local: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute generator loss (wrapper around forward method).
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            masks: Binary masks (B, 1, H, W)
            disc_pred_global: Global discriminator predictions (optional)
            disc_pred_local: Local discriminator predictions (optional)
        
        Returns:
            total_loss: Combined generator loss
            loss_dict: Dictionary of loss components
        """
        return self.forward(pred, target, disc_pred_global, disc_pred_local)

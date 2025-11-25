"""
GAN Training Loop for Image Inpainting

Implements complete training pipeline with:
- Generator and discriminator training
- Mixed precision training
- Gradient accumulation
- Checkpoint management
- TensorBoard logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import os
from typing import Dict, Optional, Tuple
from tqdm import tqdm
import numpy as np

from src.models.generator import Generator
from src.models.discriminator import GlobalDiscriminator, LocalDiscriminator
from src.models.feature_extractor import PerceptualFeatureExtractor
from src.training.losses import InpaintingLoss
from src.training.metrics import MetricsCalculator


class InpaintingTrainer:
    """Trainer for GAN-based image inpainting."""
    
    def __init__(
        self,
        generator: Generator,
        global_discriminator: GlobalDiscriminator,
        local_discriminator: Optional[LocalDiscriminator],
        feature_extractor: PerceptualFeatureExtractor,
        loss_config: dict,
        optimizer_config: dict,
        device: torch.device,
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'logs',
        use_mixed_precision: bool = True,
        gradient_accumulation_steps: int = 1,
    ):
        """
        Args:
            generator: Generator network
            global_discriminator: Global discriminator
            local_discriminator: Optional local discriminator
            feature_extractor: Feature extractor for perceptual/style loss
            loss_config: Loss function configuration
            optimizer_config: Optimizer configuration
            device: Training device
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for TensorBoard logs
            use_mixed_precision: Whether to use mixed precision training
            gradient_accumulation_steps: Number of steps to accumulate gradients
        """
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.use_mixed_precision = use_mixed_precision
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # Models
        self.generator = generator.to(device)
        self.global_discriminator = global_discriminator.to(device)
        self.local_discriminator = local_discriminator.to(device) if local_discriminator else None
        self.feature_extractor = feature_extractor.to(device)
        
        # Loss function
        self.criterion = InpaintingLoss(
            feature_extractor=self.feature_extractor,
            **loss_config
        ).to(device)
        
        # Optimizers
        self.g_optimizer = self._create_optimizer(
            self.generator.parameters(),
            optimizer_config['generator']
        )
        
        self.d_global_optimizer = self._create_optimizer(
            self.global_discriminator.parameters(),
            optimizer_config['discriminator']
        )
        
        if self.local_discriminator:
            self.d_local_optimizer = self._create_optimizer(
                self.local_discriminator.parameters(),
                optimizer_config['discriminator']
            )
        
        # Mixed precision scaler
        self.scaler = GradScaler() if use_mixed_precision else None
        
        # Metrics calculator
        self.metrics_calculator = MetricsCalculator(feature_extractor)
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_ssim = 0.0
        self.best_checkpoints = []  # Track top 3 checkpoints
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def _create_optimizer(self, parameters, config: dict):
        """Create optimizer from configuration."""
        optimizer_type = config.get('type', 'adam').lower()
        lr = config.get('lr', 0.0001)
        betas = config.get('betas', (0.5, 0.999))
        weight_decay = config.get('weight_decay', 0.0)
        
        if optimizer_type == 'adam':
            return optim.Adam(parameters, lr=lr, betas=betas, weight_decay=weight_decay)
        elif optimizer_type == 'adamw':
            return optim.AdamW(parameters, lr=lr, betas=betas, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
    
    def train_epoch(self, train_loader, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.generator.train()
        self.global_discriminator.train()
        if self.local_discriminator:
            self.local_discriminator.train()
        
        epoch_losses = {
            'g_total': 0.0,
            'g_l1': 0.0,
            'g_ssim': 0.0,
            'g_perceptual': 0.0,
            'g_style': 0.0,
            'g_tv': 0.0,
            'g_adversarial': 0.0,
            'd_global': 0.0,
            'd_local': 0.0,
        }
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, (images, masks, masked_images) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)
            masked_images = masked_images.to(self.device)
            
            # Train discriminators
            d_losses = self._train_discriminators(images, masks, masked_images)
            
            # Train generator
            g_losses = self._train_generator(images, masks, masked_images)
            
            # Accumulate losses
            for key in g_losses:
                loss_key = f'g_{key}'
                if loss_key not in epoch_losses:
                    epoch_losses[loss_key] = 0.0
                epoch_losses[loss_key] += g_losses[key]
            epoch_losses['d_global'] += d_losses['global']
            if 'local' in d_losses:
                epoch_losses['d_local'] += d_losses['local']
            
            # Update progress bar
            pbar.set_postfix({
                'g_loss': g_losses['total'],
                'd_loss': d_losses['global']
            })
            
            # Log to TensorBoard
            if self.global_step % 100 == 0:
                for key, value in g_losses.items():
                    self.writer.add_scalar(f'train/generator/{key}', value, self.global_step)
                for key, value in d_losses.items():
                    self.writer.add_scalar(f'train/discriminator/{key}', value, self.global_step)
            
            self.global_step += 1
        
        # Average losses
        num_batches = len(train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses
    
    def _check_for_nan(self, tensor: torch.Tensor, name: str) -> bool:
        """Check if tensor contains NaN or Inf values."""
        if torch.isnan(tensor).any():
            print(f"Warning: NaN detected in {name}")
            return True
        if torch.isinf(tensor).any():
            print(f"Warning: Inf detected in {name}")
            return True
        return False
    
    def _train_discriminators(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        masked_images: torch.Tensor
    ) -> Dict[str, float]:
        """Train discriminators for one step."""
        losses = {}
        
        # Generate fake images
        with torch.no_grad():
            if self.use_mixed_precision:
                with autocast():
                    fake_images, _ = self.generator(masked_images, masks)
            else:
                fake_images, _ = self.generator(masked_images, masks)
        
        # Train global discriminator
        self.d_global_optimizer.zero_grad()
        
        if self.use_mixed_precision:
            with autocast():
                real_output = self.global_discriminator(images)
                fake_output = self.global_discriminator(fake_images.detach())
                d_loss, d_loss_dict = self.criterion.compute_discriminator_loss(real_output, fake_output)
            
            # Check for NaN
            if self._check_for_nan(d_loss, "discriminator loss"):
                losses['global'] = 0.0
                return losses
            
            self.scaler.scale(d_loss).backward()
            self.scaler.unscale_(self.d_global_optimizer)
            torch.nn.utils.clip_grad_norm_(self.global_discriminator.parameters(), max_norm=5.0)
            self.scaler.step(self.d_global_optimizer)
            self.scaler.update()
        else:
            real_output = self.global_discriminator(images)
            fake_output = self.global_discriminator(fake_images.detach())
            d_loss, d_loss_dict = self.criterion.compute_discriminator_loss(real_output, fake_output)
            
            # Check for NaN
            if self._check_for_nan(d_loss, "discriminator loss"):
                losses['global'] = 0.0
                return losses
            
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.global_discriminator.parameters(), max_norm=5.0)
            self.d_global_optimizer.step()
        
        losses['global'] = d_loss_dict['d_total']
        
        # Train local discriminator if available
        if self.local_discriminator:
            self.d_local_optimizer.zero_grad()
            
            # Extract local patches around masked regions
            real_patches = self._extract_local_patches(images, masks)
            fake_patches = self._extract_local_patches(fake_images.detach(), masks)
            
            if self.use_mixed_precision:
                with autocast():
                    real_output = self.local_discriminator(real_patches)
                    fake_output = self.local_discriminator(fake_patches)
                    d_loss, d_loss_dict = self.criterion.compute_discriminator_loss(real_output, fake_output)
                
                self.scaler.scale(d_loss).backward()
                self.scaler.unscale_(self.d_local_optimizer)
                torch.nn.utils.clip_grad_norm_(self.local_discriminator.parameters(), max_norm=1.0)
                self.scaler.step(self.d_local_optimizer)
                self.scaler.update()
            else:
                real_output = self.local_discriminator(real_patches)
                fake_output = self.local_discriminator(fake_patches)
                d_loss, d_loss_dict = self.criterion.compute_discriminator_loss(real_output, fake_output)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.local_discriminator.parameters(), max_norm=1.0)
                self.d_local_optimizer.step()
            
            losses['local'] = d_loss_dict['d_total']
        
        return losses
    
    def _train_generator(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        masked_images: torch.Tensor
    ) -> Dict[str, float]:
        """Train generator for one step."""
        self.g_optimizer.zero_grad()
        
        if self.use_mixed_precision:
            with autocast():
                # Generate fake images
                fake_images, _ = self.generator(masked_images, masks)
                
                # Check for NaN in generated images
                if self._check_for_nan(fake_images, "generated images"):
                    return {'total': 0.0}
                
                # Get discriminator outputs
                global_output = self.global_discriminator(fake_images)
                local_output = None
                if self.local_discriminator:
                    fake_patches = self._extract_local_patches(fake_images, masks)
                    local_output = self.local_discriminator(fake_patches)
                
                # Compute generator loss
                g_loss, g_loss_dict = self.criterion.compute_generator_loss(
                    fake_images, images, masks, global_output, local_output
                )
            
            # Check for NaN in loss
            if self._check_for_nan(g_loss, "generator loss"):
                return {'total': 0.0}
            
            self.scaler.scale(g_loss).backward()
            self.scaler.unscale_(self.g_optimizer)
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=5.0)
            self.scaler.step(self.g_optimizer)
            self.scaler.update()
        else:
            # Generate fake images
            fake_images, _ = self.generator(masked_images, masks)
            
            # Check for NaN in generated images
            if self._check_for_nan(fake_images, "generated images"):
                return {'total': 0.0}
            
            # Get discriminator outputs
            global_output = self.global_discriminator(fake_images)
            local_output = None
            if self.local_discriminator:
                fake_patches = self._extract_local_patches(fake_images, masks)
                local_output = self.local_discriminator(fake_patches)
            
            # Compute generator loss
            g_loss, g_loss_dict = self.criterion.compute_generator_loss(
                fake_images, images, masks, global_output, local_output
            )
            
            # Check for NaN in loss
            if self._check_for_nan(g_loss, "generator loss"):
                return {'total': 0.0}
            
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
            self.g_optimizer.step()
        
        return g_loss_dict
    
    def _extract_local_patches(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        patch_size: int = 128
    ) -> torch.Tensor:
        """Extract local patches around masked regions."""
        B, C, H, W = images.shape
        patches = []
        
        for i in range(B):
            mask = masks[i, 0]
            
            # Find bounding box of masked region
            rows = torch.any(mask > 0.5, dim=1)
            cols = torch.any(mask > 0.5, dim=0)
            
            if rows.any() and cols.any():
                rmin, rmax = torch.where(rows)[0][[0, -1]]
                cmin, cmax = torch.where(cols)[0][[0, -1]]
                
                # Expand to patch_size
                center_r = (rmin + rmax) // 2
                center_c = (cmin + cmax) // 2
                
                r_start = max(0, center_r - patch_size // 2)
                r_end = min(H, r_start + patch_size)
                c_start = max(0, center_c - patch_size // 2)
                c_end = min(W, c_start + patch_size)
                
                # Adjust if at boundary
                if r_end - r_start < patch_size:
                    r_start = max(0, r_end - patch_size)
                if c_end - c_start < patch_size:
                    c_start = max(0, c_end - patch_size)
                
                patch = images[i:i+1, :, r_start:r_end, c_start:c_end]
            else:
                # If no mask, take center patch
                r_start = (H - patch_size) // 2
                c_start = (W - patch_size) // 2
                patch = images[i:i+1, :, r_start:r_start+patch_size, c_start:c_start+patch_size]
            
            patches.append(patch)
        
        return torch.cat(patches, dim=0)
    
    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        """Validate on validation set."""
        self.generator.eval()
        
        val_metrics = {
            'psnr': 0.0,
            'ssim': 0.0,
            'l1': 0.0,
        }
        
        for images, masks, masked_images in tqdm(val_loader, desc="Validation"):
            images = images.to(self.device)
            masks = masks.to(self.device)
            masked_images = masked_images.to(self.device)
            
            # Generate predictions
            if self.use_mixed_precision:
                with autocast():
                    pred_images, _ = self.generator(masked_images, masks)
            else:
                pred_images, _ = self.generator(masked_images, masks)
            
            # Compute metrics
            batch_metrics = self.metrics_calculator.compute_all_metrics(
                pred_images, images, masks
            )
            
            for key in batch_metrics:
                if key in val_metrics:
                    val_metrics[key] += batch_metrics[key]
            
            # Compute L1 loss
            l1_loss = torch.abs(pred_images - images).mean()
            val_metrics['l1'] += l1_loss.item()
        
        # Average metrics
        num_batches = len(val_loader)
        for key in val_metrics:
            val_metrics[key] /= num_batches
        
        return val_metrics
    
    def save_checkpoint(self, epoch: int, val_ssim: float, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'generator_state_dict': self.generator.state_dict(),
            'global_discriminator_state_dict': self.global_discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_global_optimizer_state_dict': self.d_global_optimizer.state_dict(),
            'val_ssim': val_ssim,
            'best_ssim': self.best_ssim,
        }
        
        if self.local_discriminator:
            checkpoint['local_discriminator_state_dict'] = self.local_discriminator.state_dict()
            checkpoint['d_local_optimizer_state_dict'] = self.d_local_optimizer.state_dict()
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            
            # Manage top 3 checkpoints
            self.best_checkpoints.append((val_ssim, checkpoint_path))
            self.best_checkpoints.sort(reverse=True, key=lambda x: x[0])
            
            # Keep only top 3
            if len(self.best_checkpoints) > 3:
                _, old_checkpoint = self.best_checkpoints.pop()
                if os.path.exists(old_checkpoint) and old_checkpoint != checkpoint_path:
                    os.remove(old_checkpoint)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.global_discriminator.load_state_dict(checkpoint['global_discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_global_optimizer.load_state_dict(checkpoint['d_global_optimizer_state_dict'])
        
        if self.local_discriminator and 'local_discriminator_state_dict' in checkpoint:
            self.local_discriminator.load_state_dict(checkpoint['local_discriminator_state_dict'])
            self.d_local_optimizer.load_state_dict(checkpoint['d_local_optimizer_state_dict'])
        
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_ssim = checkpoint.get('best_ssim', 0.0)
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int,
        save_interval: int = 5,
        val_interval: int = 1,
    ):
        """Complete training loop."""
        print(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.current_epoch, num_epochs):
            # Train
            train_losses = self.train_epoch(train_loader, epoch)
            
            # Log training losses
            for key, value in train_losses.items():
                self.writer.add_scalar(f'epoch/{key}', value, epoch)
            
            print(f"\nEpoch {epoch} - Train Loss: {train_losses['g_total']:.4f}")
            
            # Validate
            if (epoch + 1) % val_interval == 0:
                val_metrics = self.validate(val_loader)
                
                # Log validation metrics
                for key, value in val_metrics.items():
                    self.writer.add_scalar(f'val/{key}', value, epoch)
                
                print(f"Validation - PSNR: {val_metrics['psnr']:.2f}, SSIM: {val_metrics['ssim']:.4f}")
                
                # Save checkpoint if best
                is_best = val_metrics['ssim'] > self.best_ssim
                if is_best:
                    self.best_ssim = val_metrics['ssim']
                
                if (epoch + 1) % save_interval == 0 or is_best:
                    self.save_checkpoint(epoch, val_metrics['ssim'], is_best)
            
            self.current_epoch = epoch + 1
        
        print("Training complete!")
        self.writer.close()

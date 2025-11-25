"""
Unit Tests for Training Components
"""

import unittest
import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.training.losses import (
    L1Loss, SSIMLoss, PerceptualLoss, StyleLoss,
    TotalVariationLoss, AdversarialLoss, InpaintingLoss
)
from src.training.metrics import compute_psnr, compute_ssim, compute_fid
from src.models.feature_extractor import PerceptualFeatureExtractor


class TestLossFunctions(unittest.TestCase):
    """Test loss function implementations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.channels = 3
        self.height = 64
        self.width = 64
        
        # Create sample tensors
        self.pred = torch.randn(self.batch_size, self.channels, self.height, self.width)
        self.target = torch.randn(self.batch_size, self.channels, self.height, self.width)
        self.mask = torch.randint(0, 2, (self.batch_size, 1, self.height, self.width)).float()
    
    def test_l1_loss(self):
        """Test L1 loss computation."""
        loss_fn = L1Loss()
        
        # Without mask
        loss = loss_fn(self.pred, self.target)
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)
        
        # With mask
        loss_masked = loss_fn(self.pred, self.target, self.mask)
        self.assertIsInstance(loss_masked.item(), float)
        self.assertGreater(loss_masked.item(), 0)
    
    def test_ssim_loss(self):
        """Test SSIM loss computation."""
        loss_fn = SSIMLoss()
        
        # Normalize to [0, 1]
        pred = (self.pred + 1) / 2
        target = (self.target + 1) / 2
        
        loss = loss_fn(pred, target)
        self.assertIsInstance(loss.item(), float)
        self.assertGreaterEqual(loss.item(), 0)
        self.assertLessEqual(loss.item(), 1)
    
    def test_total_variation_loss(self):
        """Test total variation loss."""
        loss_fn = TotalVariationLoss()
        
        loss = loss_fn(self.pred)
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)
    
    def test_adversarial_loss_lsgan(self):
        """Test LSGAN adversarial loss."""
        loss_fn = AdversarialLoss(loss_type='lsgan')
        
        disc_output = torch.randn(self.batch_size, 1, 8, 8)
        
        # Real loss
        loss_real = loss_fn(disc_output, is_real=True)
        self.assertIsInstance(loss_real.item(), float)
        
        # Fake loss
        loss_fake = loss_fn(disc_output, is_real=False)
        self.assertIsInstance(loss_fake.item(), float)
    
    def test_adversarial_loss_hinge(self):
        """Test Hinge adversarial loss."""
        loss_fn = AdversarialLoss(loss_type='hinge')
        
        disc_output = torch.randn(self.batch_size, 1, 8, 8)
        
        # Real loss
        loss_real = loss_fn(disc_output, is_real=True)
        self.assertIsInstance(loss_real.item(), float)
        
        # Fake loss
        loss_fake = loss_fn(disc_output, is_real=False)
        self.assertIsInstance(loss_fake.item(), float)
    
    def test_perceptual_loss(self):
        """Test perceptual loss."""
        feature_extractor = PerceptualFeatureExtractor(in_channels=3)
        loss_fn = PerceptualLoss(feature_extractor)
        
        loss = loss_fn(self.pred, self.target)
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)
    
    def test_style_loss(self):
        """Test style loss."""
        feature_extractor = PerceptualFeatureExtractor(in_channels=3)
        loss_fn = StyleLoss(feature_extractor)
        
        loss = loss_fn(self.pred, self.target)
        self.assertIsInstance(loss.item(), float)
        self.assertGreater(loss.item(), 0)
    
    def test_inpainting_loss(self):
        """Test combined inpainting loss."""
        feature_extractor = PerceptualFeatureExtractor(in_channels=3)
        loss_fn = InpaintingLoss(feature_extractor)
        
        # Create discriminator outputs
        global_disc_output = torch.randn(self.batch_size, 1, 8, 8)
        local_disc_output = torch.randn(self.batch_size, 1, 4, 4)
        
        # Generator loss
        g_loss, g_loss_dict = loss_fn.compute_generator_loss(
            self.pred, self.target, self.mask,
            global_disc_output, local_disc_output
        )
        
        self.assertIsInstance(g_loss.item(), float)
        self.assertIn('total', g_loss_dict)
        self.assertIn('l1', g_loss_dict)
        self.assertIn('ssim', g_loss_dict)
        
        # Discriminator loss
        real_output = torch.randn(self.batch_size, 1, 8, 8)
        fake_output = torch.randn(self.batch_size, 1, 8, 8)
        
        d_loss, d_loss_dict = loss_fn.compute_discriminator_loss(
            real_output, fake_output
        )
        
        self.assertIsInstance(d_loss.item(), float)
        self.assertIn('total', d_loss_dict)
        self.assertIn('real', d_loss_dict)
        self.assertIn('fake', d_loss_dict)


class TestMetrics(unittest.TestCase):
    """Test metric computations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 2
        self.channels = 3
        self.height = 64
        self.width = 64
        
        # Create sample tensors (normalized to [0, 1])
        self.pred = torch.rand(self.batch_size, self.channels, self.height, self.width)
        self.target = torch.rand(self.batch_size, self.channels, self.height, self.width)
        self.mask = torch.randint(0, 2, (self.batch_size, 1, self.height, self.width)).float()
    
    def test_psnr(self):
        """Test PSNR computation."""
        psnr = compute_psnr(self.pred, self.target)
        self.assertIsInstance(psnr, float)
        self.assertGreater(psnr, 0)
        
        # Test with mask
        psnr_masked = compute_psnr(self.pred, self.target, self.mask)
        self.assertIsInstance(psnr_masked, float)
        self.assertGreater(psnr_masked, 0)
    
    def test_ssim(self):
        """Test SSIM computation."""
        ssim = compute_ssim(self.pred, self.target)
        self.assertIsInstance(ssim, float)
        self.assertGreaterEqual(ssim, 0)
        self.assertLessEqual(ssim, 1)
    
    def test_fid(self):
        """Test FID computation."""
        # Create feature vectors
        real_features = torch.randn(100, 512)
        fake_features = torch.randn(100, 512)
        
        fid = compute_fid(real_features, fake_features)
        self.assertIsInstance(fid, float)
        self.assertGreater(fid, 0)
    
    def test_identical_images_psnr(self):
        """Test PSNR with identical images."""
        psnr = compute_psnr(self.pred, self.pred)
        self.assertEqual(psnr, float('inf'))
    
    def test_identical_images_ssim(self):
        """Test SSIM with identical images."""
        ssim = compute_ssim(self.pred, self.pred)
        self.assertAlmostEqual(ssim, 1.0, places=5)


class TestDataPipeline(unittest.TestCase):
    """Test data loading and augmentation."""
    
    def test_mask_generator(self):
        """Test mask generation."""
        from src.data.mask_generator import MaskGenerator
        
        generator = MaskGenerator(
            mask_type='irregular',
            max_vertex=12,
            max_length=100,
            max_brush_width=40
        )
        
        mask = generator.generate_mask(256, 256)
        
        self.assertEqual(mask.shape, (256, 256))
        self.assertTrue(np.all((mask == 0) | (mask == 1)))
    
    def test_augmentation_pipeline(self):
        """Test augmentation pipeline."""
        from src.data.augmentations import get_augmentation_pipeline
        
        # Training pipeline
        train_transform = get_augmentation_pipeline(
            image_size=256,
            is_training=True
        )
        self.assertIsNotNone(train_transform)
        
        # Validation pipeline
        val_transform = get_augmentation_pipeline(
            image_size=256,
            is_training=False
        )
        self.assertIsNotNone(val_transform)


class TestTrainerComponents(unittest.TestCase):
    """Test trainer helper functions."""
    
    def test_checkpoint_save_load(self):
        """Test checkpoint saving and loading."""
        from src.models.generator import Generator
        
        # Create model
        model = Generator(
            in_channels=3,
            out_channels=3,
            base_channels=32,
            num_levels=2
        )
        
        # Save checkpoint
        checkpoint = {
            'epoch': 10,
            'model_state_dict': model.state_dict(),
        }
        
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pth') as f:
            torch.save(checkpoint, f.name)
            
            # Load checkpoint
            loaded = torch.load(f.name)
            self.assertEqual(loaded['epoch'], 10)
            self.assertIn('model_state_dict', loaded)
            
            # Cleanup
            os.unlink(f.name)


def run_tests():
    """Run all tests."""
    unittest.main(argv=[''], verbosity=2, exit=False)


if __name__ == '__main__':
    run_tests()

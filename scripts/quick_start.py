"""
Quick Start Script for NeuralErase Pro

Downloads sample data and runs a quick training test.
"""

import os
import sys
import argparse
import urllib.request
import zipfile
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def create_directory_structure():
    """Create necessary directories."""
    directories = [
        'data/raw/images/train',
        'data/raw/images/val',
        'data/raw/images/test',
        'checkpoints',
        'logs',
        'outputs',
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")


def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'torch',
        'torchvision',
        'albumentations',
        'opencv-python',
        'numpy',
        'pillow',
        'pyyaml',
        'tqdm',
        'tensorboard',
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages:")
        for package in missing_packages:
            print(f"  - {package}")
        print("\nInstall them with:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("All required packages are installed!")
    return True


def generate_sample_data(num_samples: int = 100):
    """Generate synthetic sample data for testing."""
    import torch
    import numpy as np
    from PIL import Image
    
    print(f"\nGenerating {num_samples} synthetic images...")
    
    # Generate training images
    for i in range(int(num_samples * 0.8)):
        # Create random colored image
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        # Add some structure (circles, rectangles)
        import cv2
        cv2.circle(img, (128, 128), 50, (255, 0, 0), -1)
        cv2.rectangle(img, (50, 50), (150, 150), (0, 255, 0), 2)
        
        # Save
        Image.fromarray(img).save(f'data/raw/images/train/sample_{i:04d}.png')
    
    # Generate validation images
    for i in range(int(num_samples * 0.1)):
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        cv2.circle(img, (128, 128), 40, (0, 0, 255), -1)
        Image.fromarray(img).save(f'data/raw/images/val/sample_{i:04d}.png')
    
    # Generate test images
    for i in range(int(num_samples * 0.1)):
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        cv2.rectangle(img, (80, 80), (180, 180), (255, 255, 0), -1)
        Image.fromarray(img).save(f'data/raw/images/test/sample_{i:04d}.png')
    
    print(f"Generated {num_samples} sample images!")


def run_quick_test():
    """Run a quick training test."""
    print("\nRunning quick training test (5 epochs)...")
    
    # Modify config for quick test
    import yaml
    
    config_path = 'config/train_config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Quick test settings
    config['training']['num_epochs'] = 5
    config['training']['batch_size'] = 4
    config['training']['save_interval'] = 2
    config['training']['val_interval'] = 1
    
    # Save temporary config
    test_config_path = 'config/train_config_test.yaml'
    with open(test_config_path, 'w') as f:
        yaml.dump(config, f)
    
    # Run training
    import subprocess
    result = subprocess.run([
        sys.executable,
        'scripts/train.py',
        '--config', test_config_path
    ])
    
    if result.returncode == 0:
        print("\n✓ Quick test completed successfully!")
        print("\nNext steps:")
        print("1. Review the training logs in 'logs/' directory")
        print("2. Check TensorBoard: tensorboard --logdir logs")
        print("3. Modify config/train_config.yaml for full training")
        print("4. Run: python scripts/train.py")
    else:
        print("\n✗ Quick test failed. Check the error messages above.")
    
    # Cleanup
    os.remove(test_config_path)


def main():
    parser = argparse.ArgumentParser(description='Quick start for NeuralErase Pro')
    parser.add_argument('--skip-data', action='store_true',
                        help='Skip sample data generation')
    parser.add_argument('--skip-test', action='store_true',
                        help='Skip quick training test')
    parser.add_argument('--num-samples', type=int, default=100,
                        help='Number of sample images to generate')
    
    args = parser.parse_args()
    
    print("="*60)
    print("NeuralErase Pro - Quick Start")
    print("="*60)
    
    # Check dependencies
    print("\n[1/4] Checking dependencies...")
    if not check_dependencies():
        return
    
    # Create directories
    print("\n[2/4] Creating directory structure...")
    create_directory_structure()
    
    # Generate sample data
    if not args.skip_data:
        print("\n[3/4] Generating sample data...")
        generate_sample_data(args.num_samples)
    else:
        print("\n[3/4] Skipping sample data generation")
    
    # Run quick test
    if not args.skip_test:
        print("\n[4/4] Running quick training test...")
        try:
            run_quick_test()
        except Exception as e:
            print(f"\nError during quick test: {e}")
            print("You can still run training manually with:")
            print("python scripts/train.py")
    else:
        print("\n[4/4] Skipping quick training test")
        print("\nSetup complete! Run training with:")
        print("python scripts/train.py")


if __name__ == '__main__':
    main()

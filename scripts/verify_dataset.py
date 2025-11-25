"""
Dataset Verification Script

Checks dataset integrity and provides statistics.
"""

import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np


def verify_dataset(data_dir: str):
    """
    Verify dataset structure and integrity.
    
    Args:
        data_dir: Root directory containing train/val/test folders
    """
    data_path = Path(data_dir)
    
    print("="*60)
    print("Dataset Verification")
    print("="*60)
    print(f"Directory: {data_dir}\n")
    
    # Check directory structure
    required_dirs = ['train', 'val']
    optional_dirs = ['test']
    
    print("Checking directory structure...")
    for dir_name in required_dirs:
        dir_path = data_path / dir_name
        if not dir_path.exists():
            print(f"❌ Missing required directory: {dir_name}")
            return False
        else:
            print(f"✓ Found: {dir_name}/")
    
    for dir_name in optional_dirs:
        dir_path = data_path / dir_name
        if dir_path.exists():
            print(f"✓ Found: {dir_name}/")
        else:
            print(f"⚠ Optional directory not found: {dir_name}/")
    
    print()
    
    # Check each split
    splits = ['train', 'val', 'test']
    stats = {}
    
    for split in splits:
        split_path = data_path / split
        if not split_path.exists():
            continue
        
        print(f"\nAnalyzing {split} set...")
        print("-" * 60)
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
        image_files = [
            f for f in split_path.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]
        
        if len(image_files) == 0:
            print(f"❌ No images found in {split}/")
            continue
        
        print(f"Total images: {len(image_files)}")
        
        # Analyze images
        valid_count = 0
        corrupted_files = []
        sizes = []
        formats = {}
        
        for img_file in tqdm(image_files, desc=f"Checking {split}"):
            try:
                with Image.open(img_file) as img:
                    # Check if image can be loaded
                    img.verify()
                    
                # Reopen to get size (verify closes the file)
                with Image.open(img_file) as img:
                    sizes.append(img.size)
                    fmt = img.format
                    formats[fmt] = formats.get(fmt, 0) + 1
                    valid_count += 1
                    
            except Exception as e:
                corrupted_files.append((img_file.name, str(e)))
        
        # Print statistics
        print(f"\nValid images: {valid_count}/{len(image_files)}")
        
        if corrupted_files:
            print(f"\n❌ Corrupted files ({len(corrupted_files)}):")
            for filename, error in corrupted_files[:10]:  # Show first 10
                print(f"  - {filename}: {error}")
            if len(corrupted_files) > 10:
                print(f"  ... and {len(corrupted_files) - 10} more")
        else:
            print("✓ All images are valid")
        
        # Size statistics
        if sizes:
            widths = [s[0] for s in sizes]
            heights = [s[1] for s in sizes]
            
            print(f"\nImage size statistics:")
            print(f"  Width:  min={min(widths)}, max={max(widths)}, avg={np.mean(widths):.0f}")
            print(f"  Height: min={min(heights)}, max={max(heights)}, avg={np.mean(heights):.0f}")
            
            # Check if any images are too small
            min_size = 256
            small_images = sum(1 for w, h in sizes if w < min_size or h < min_size)
            if small_images > 0:
                print(f"\n⚠ Warning: {small_images} images are smaller than {min_size}x{min_size}")
        
        # Format statistics
        print(f"\nImage formats:")
        for fmt, count in sorted(formats.items(), key=lambda x: x[1], reverse=True):
            print(f"  {fmt}: {count} ({count/len(image_files)*100:.1f}%)")
        
        stats[split] = {
            'total': len(image_files),
            'valid': valid_count,
            'corrupted': len(corrupted_files),
            'formats': formats
        }
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    total_images = sum(s['total'] for s in stats.values())
    total_valid = sum(s['valid'] for s in stats.values())
    total_corrupted = sum(s['corrupted'] for s in stats.values())
    
    print(f"Total images: {total_images}")
    print(f"Valid images: {total_valid}")
    print(f"Corrupted images: {total_corrupted}")
    
    if total_corrupted == 0:
        print("\n✓ Dataset verification passed!")
        return True
    else:
        print(f"\n⚠ Found {total_corrupted} corrupted images")
        print("Consider removing or replacing them before training")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Verify dataset integrity and structure'
    )
    parser.add_argument(
        '--data-dir',
        required=True,
        help='Root directory containing train/val/test folders'
    )
    
    args = parser.parse_args()
    
    verify_dataset(args.data_dir)


if __name__ == '__main__':
    main()

"""
Split Annotation Files into Train/Val/Test Sets

Organizes annotation files (JSON, XML, etc.) from a single directory into train/val/test splits.
"""

import os
import shutil
from pathlib import Path
import argparse
import random
from tqdm import tqdm


def split_annotations(
    input_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Split annotation files into train/val/test sets.
    
    Args:
        input_dir: Directory containing all annotation files
        output_dir: Output directory for splits
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.01:
        raise ValueError("Ratios must sum to 1.0")
    
    # Get all annotation files
    annotation_extensions = {'.json', '.xml', '.txt', '.csv'}
    input_path = Path(input_dir)
    
    print(f"Scanning directory: {input_dir}")
    all_files = [
        f for f in input_path.rglob('*')
        if f.is_file() and f.suffix.lower() in annotation_extensions
    ]
    
    if len(all_files) == 0:
        raise ValueError(f"No annotation files found in {input_dir}")
    
    print(f"Found {len(all_files)} annotation files")
    
    # Shuffle
    random.shuffle(all_files)
    
    # Calculate splits
    total = len(all_files)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    
    train_files = all_files[:train_count]
    val_files = all_files[train_count:train_count + val_count]
    test_files = all_files[train_count + val_count:]
    
    # Create output directories
    output_path = Path(output_dir)
    train_dir = output_path / 'train'
    val_dir = output_path / 'val'
    test_dir = output_path / 'test'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy files
    print(f"\nCopying {len(train_files)} training files...")
    for i, file in enumerate(tqdm(train_files)):
        shutil.copy2(file, train_dir / f'{i:06d}{file.suffix}')
    
    print(f"Copying {len(val_files)} validation files...")
    for i, file in enumerate(tqdm(val_files)):
        shutil.copy2(file, val_dir / f'{i:06d}{file.suffix}')
    
    print(f"Copying {len(test_files)} test files...")
    for i, file in enumerate(tqdm(test_files)):
        shutil.copy2(file, test_dir / f'{i:06d}{file.suffix}')
    
    # Print summary
    print(f"\n{'='*50}")
    print("Annotation Split Complete!")
    print(f"{'='*50}")
    print(f"Train: {len(train_files)} ({train_ratio*100:.1f}%)")
    print(f"Val:   {len(val_files)} ({val_ratio*100:.1f}%)")
    print(f"Test:  {len(test_files)} ({test_ratio*100:.1f}%)")
    print(f"Total: {total}")
    print(f"{'='*50}")
    print(f"\nOutput directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Split annotation files into train/val/test sets'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='Input directory with all annotation files'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Output directory for train/val/test splits'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='Training set ratio (default: 0.8)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.1,
        help='Validation set ratio (default: 0.1)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='Test set ratio (default: 0.1)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    split_annotations(
        args.input,
        args.output,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed
    )


if __name__ == '__main__':
    main()

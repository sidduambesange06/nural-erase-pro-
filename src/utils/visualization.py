"""
Visualization utilities for results and metrics
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional
import cv2


def visualize_results(
    original: np.ndarray,
    masked: np.ndarray,
    result: np.ndarray,
    mask: np.ndarray,
    save_path: Optional[str] = None
):
    """
    Visualize inpainting results.
    
    Args:
        original: Original image
        masked: Masked image
        result: Inpainting result
        mask: Binary mask
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(cv2.cvtColor(masked, cv2.COLOR_BGR2RGB))
    axes[1].set_title('Masked')
    axes[1].axis('off')
    
    axes[2].imshow(mask, cmap='gray')
    axes[2].set_title('Mask')
    axes[2].axis('off')
    
    axes[3].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    axes[3].set_title('Result')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def create_comparison_grid(
    images: List[np.ndarray],
    titles: List[str],
    save_path: Optional[str] = None
):
    """
    Create a grid comparison of multiple images.
    
    Args:
        images: List of images to compare
        titles: List of titles for each image
        save_path: Path to save grid
    """
    n = len(images)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    
    if rows == 1:
        axes = [axes] if cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for idx, (img, title) in enumerate(zip(images, titles)):
        if img.ndim == 2:
            axes[idx].imshow(img, cmap='gray')
        else:
            axes[idx].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(title)
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(len(images), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

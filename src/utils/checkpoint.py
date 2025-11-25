"""
Checkpoint management utilities
"""

import torch
import os
from typing import Dict, Any


def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    is_best: bool = False
):
    """
    Save model checkpoint.
    
    Args:
        state: Dictionary containing model state and metadata
        filepath: Path to save checkpoint
        is_best: Whether this is the best model so far
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    
    if is_best:
        best_path = os.path.join(
            os.path.dirname(filepath),
            'best_model.pth'
        )
        torch.save(state, best_path)


def load_checkpoint(
    filepath: str,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        device: Device to load checkpoint to
    
    Returns:
        Dictionary containing checkpoint data
    """
    checkpoint = torch.load(filepath, map_location=device)
    return checkpoint

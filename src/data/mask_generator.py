"""Irregular Mask Generation for Inpainting Training"""

import numpy as np
import cv2
from typing import Tuple


class MaskGenerator:
    """Wrapper class for mask generation."""
    
    def __init__(self, max_parts: int = 5, max_vertex: int = 10, 
                 max_length: int = 100, max_brush_width: int = 40,
                 min_brush_width: int = 10, **kwargs):
        self.max_parts = max_parts
        self.max_vertex = max_vertex
        self.max_length = max_length
        self.max_brush_width = max_brush_width
        self.min_brush_width = min_brush_width
    
    def generate_mask(self, height: int, width: int) -> np.ndarray:
        """Generate irregular mask."""
        return generate_irregular_mask(
            height, width,
            self.max_parts, self.max_vertex,
            self.max_length, self.max_brush_width,
            self.min_brush_width
        )


def generate_irregular_mask(
    height: int,
    width: int,
    max_parts: int = 5,
    max_vertex: int = 10,
    max_length: int = 100,
    max_brush_width: int = 40,
    min_brush_width: int = 10,
) -> np.ndarray:
    """
    Generate irregular mask with random strokes.
    
    Args:
        height: Mask height
        width: Mask width
        max_parts: Maximum number of stroke parts
        max_vertex: Maximum vertices per stroke
        max_length: Maximum length of each stroke segment
        max_brush_width: Maximum brush width
        min_brush_width: Minimum brush width
    
    Returns:
        Binary mask (H, W) with 1=masked, 0=valid
    """
    mask = np.zeros((height, width), dtype=np.float32)
    
    num_parts = np.random.randint(1, max_parts + 1)
    
    for _ in range(num_parts):
        num_vertex = np.random.randint(1, max_vertex + 1)
        start_x = np.random.randint(0, width)
        start_y = np.random.randint(0, height)
        
        for _ in range(num_vertex):
            angle = np.random.uniform(0, 2 * np.pi)
            length = np.random.randint(10, max_length)
            brush_width = np.random.randint(min_brush_width, max_brush_width)
            
            end_x = int(start_x + length * np.cos(angle))
            end_y = int(start_y + length * np.sin(angle))
            
            end_x = np.clip(end_x, 0, width - 1)
            end_y = np.clip(end_y, 0, height - 1)
            
            cv2.line(mask, (start_x, start_y), (end_x, end_y), 1.0, brush_width)
            
            start_x, start_y = end_x, end_y
    
    return mask

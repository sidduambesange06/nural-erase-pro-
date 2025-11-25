"""
Post-Processing for Inpainting Results

Implements Poisson blending, edge smoothing, and color correction.
"""

import cv2
import numpy as np
from typing import Optional


class PostProcessor:
    """Post-processing pipeline for inpainting results."""
    
    def __init__(
        self,
        use_poisson: bool = True,
        use_bilateral: bool = True,
        use_histogram: bool = False
    ):
        """
        Args:
            use_poisson: Apply Poisson blending
            use_bilateral: Apply bilateral filtering for edge smoothing
            use_histogram: Apply histogram matching
        """
        self.use_poisson = use_poisson
        self.use_bilateral = use_bilateral
        self.use_histogram = use_histogram
    
    def process(
        self,
        result: np.ndarray,
        mask: np.ndarray,
        original: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Apply post-processing to inpainting result.
        
        Args:
            result: Inpainted image (H, W, 3)
            mask: Binary mask (H, W) where 255 = inpainted region
            original: Original image for histogram matching (optional)
        
        Returns:
            Post-processed image
        """
        processed = result.copy()
        
        # Ensure mask is binary
        mask = (mask > 127).astype(np.uint8) * 255
        
        # Poisson blending
        if self.use_poisson:
            processed = self._poisson_blend(processed, mask)
        
        # Bilateral filtering for edge smoothing
        if self.use_bilateral:
            processed = self._bilateral_filter(processed, mask)
        
        # Histogram matching
        if self.use_histogram and original is not None:
            processed = self._histogram_match(processed, original, mask)
        
        return processed
    
    def _poisson_blend(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Apply Poisson blending for seamless integration.
        
        Uses OpenCV's seamlessClone for gradient-domain blending.
        """
        try:
            # Find center of mask
            coords = np.where(mask > 0)
            if len(coords[0]) == 0:
                return image
            
            center_y = int(np.mean(coords[0]))
            center_x = int(np.mean(coords[1]))
            center = (center_x, center_y)
            
            # Apply seamless cloning
            result = cv2.seamlessClone(
                image,
                image,
                mask,
                center,
                cv2.NORMAL_CLONE
            )
            
            return result
        except Exception as e:
            print(f"Poisson blending failed: {e}")
            return image
    
    def _bilateral_filter(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        d: int = 9,
        sigma_color: float = 75,
        sigma_space: float = 75
    ) -> np.ndarray:
        """
        Apply bilateral filtering for edge-preserving smoothing.
        
        Args:
            image: Input image
            mask: Mask indicating regions to filter
            d: Diameter of pixel neighborhood
            sigma_color: Filter sigma in color space
            sigma_space: Filter sigma in coordinate space
        """
        # Dilate mask slightly to include boundary
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)
        
        # Apply bilateral filter
        filtered = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        
        # Blend filtered result only in masked regions
        mask_float = mask_dilated.astype(float) / 255.0
        mask_float = np.expand_dims(mask_float, axis=2)
        
        result = filtered * mask_float + image * (1 - mask_float)
        
        return result.astype(np.uint8)
    
    def _histogram_match(
        self,
        source: np.ndarray,
        reference: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Match histogram of inpainted region to surrounding context.
        
        Args:
            source: Inpainted image
            reference: Original image for reference
            mask: Mask of inpainted region
        """
        result = source.copy()
        
        # Invert mask to get context region
        context_mask = 255 - mask
        
        # Match histogram for each channel
        for c in range(3):
            # Get histograms
            source_hist = cv2.calcHist(
                [source], [c], mask, [256], [0, 256]
            )
            ref_hist = cv2.calcHist(
                [reference], [c], context_mask, [256], [0, 256]
            )
            
            # Compute CDFs
            source_cdf = source_hist.cumsum()
            ref_cdf = ref_hist.cumsum()
            
            # Normalize
            source_cdf = source_cdf / source_cdf[-1]
            ref_cdf = ref_cdf / ref_cdf[-1]
            
            # Create lookup table
            lookup = np.zeros(256, dtype=np.uint8)
            for i in range(256):
                j = np.argmin(np.abs(ref_cdf - source_cdf[i]))
                lookup[i] = j
            
            # Apply lookup table only to masked region
            channel = result[:, :, c]
            matched = cv2.LUT(channel, lookup)
            
            mask_bool = mask > 127
            channel[mask_bool] = matched[mask_bool]
            result[:, :, c] = channel
        
        return result
    
    def smooth_boundary(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        feather_radius: int = 5
    ) -> np.ndarray:
        """
        Smooth the boundary between inpainted and original regions.
        
        Args:
            image: Input image
            mask: Binary mask
            feather_radius: Radius for feathering
        """
        # Create feathered mask
        mask_float = mask.astype(float) / 255.0
        mask_feathered = cv2.GaussianBlur(
            mask_float,
            (feather_radius * 2 + 1, feather_radius * 2 + 1),
            0
        )
        
        # Apply feathered blending
        mask_3ch = np.expand_dims(mask_feathered, axis=2)
        result = image * mask_3ch + image * (1 - mask_3ch)
        
        return result.astype(np.uint8)
    
    def color_correction(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Apply color correction to match surrounding context.
        
        Args:
            image: Input image
            mask: Mask of inpainted region
        """
        result = image.copy()
        
        # Get context region (dilated inverse mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        context_mask = cv2.dilate(255 - mask, kernel, iterations=1)
        context_mask = cv2.bitwise_and(context_mask, 255 - mask)
        
        if context_mask.sum() == 0:
            return result
        
        # Compute mean and std of context
        for c in range(3):
            channel = image[:, :, c]
            context_pixels = channel[context_mask > 0]
            
            if len(context_pixels) == 0:
                continue
            
            context_mean = context_pixels.mean()
            context_std = context_pixels.std()
            
            # Get inpainted region
            inpaint_pixels = channel[mask > 0]
            if len(inpaint_pixels) == 0:
                continue
            
            inpaint_mean = inpaint_pixels.mean()
            inpaint_std = inpaint_pixels.std()
            
            # Normalize and rescale
            if inpaint_std > 0:
                normalized = (channel[mask > 0] - inpaint_mean) / inpaint_std
                corrected = normalized * context_std + context_mean
                corrected = np.clip(corrected, 0, 255)
                
                result_channel = result[:, :, c]
                result_channel[mask > 0] = corrected
                result[:, :, c] = result_channel
        
        return result

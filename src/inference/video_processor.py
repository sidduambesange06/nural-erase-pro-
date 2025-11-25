"""
Video Inpainting with Temporal Consistency

Handles frame-by-frame inpainting with optical flow and temporal smoothing.
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
from src.inference.inpainter import Inpainter


class VideoProcessor:
    """Process videos with temporal consistency."""
    
    def __init__(
        self,
        inpainter: Inpainter,
        use_optical_flow: bool = True,
        temporal_smoothing: float = 0.3
    ):
        """
        Args:
            inpainter: Inpainter instance
            use_optical_flow: Use optical flow for mask propagation
            temporal_smoothing: EMA coefficient for temporal smoothing (0-1)
        """
        self.inpainter = inpainter
        self.use_optical_flow = use_optical_flow
        self.temporal_smoothing = temporal_smoothing
        
        self.prev_frame = None
        self.prev_result = None
    
    def process_video(
        self,
        video_path: str,
        mask_path: str,
        output_path: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ):
        """
        Process entire video file.
        
        Args:
            video_path: Path to input video
            mask_path: Path to mask video or single mask image
            output_path: Path to output video
            start_frame: Starting frame number
            end_frame: Ending frame number (None = all frames)
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if end_frame is None:
            end_frame = total_frames
        
        # Setup output writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Load mask
        mask_cap = None
        static_mask = None
        
        if mask_path.endswith(('.mp4', '.avi', '.mov')):
            mask_cap = cv2.VideoCapture(mask_path)
        else:
            static_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            static_mask = cv2.resize(static_mask, (width, height))
        
        # Process frames
        frame_idx = 0
        self.prev_frame = None
        self.prev_result = None
        
        print(f"Processing video: {total_frames} frames")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame_idx >= end_frame:
                break
            
            if frame_idx < start_frame:
                frame_idx += 1
                continue
            
            # Get mask for this frame
            if mask_cap is not None:
                ret_mask, mask = mask_cap.read()
                if not ret_mask:
                    break
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            else:
                mask = static_mask.copy()
            
            # Process frame
            result = self.process_frame(frame, mask)
            
            # Write output
            out.write(result)
            
            if frame_idx % 30 == 0:
                print(f"Processed {frame_idx}/{end_frame} frames")
            
            frame_idx += 1
        
        # Cleanup
        cap.release()
        if mask_cap is not None:
            mask_cap.release()
        out.release()
        
        print(f"Video saved to: {output_path}")
    
    def process_frame(
        self,
        frame: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Process single frame with temporal consistency.
        
        Args:
            frame: Input frame (H, W, 3)
            mask: Binary mask (H, W)
        
        Returns:
            Inpainted frame
        """
        # Propagate mask using optical flow
        if self.use_optical_flow and self.prev_frame is not None:
            mask = self._propagate_mask(self.prev_frame, frame, mask)
        
        # Inpaint frame
        result = self.inpainter.inpaint(frame, mask)
        
        # Temporal smoothing
        if self.prev_result is not None:
            result = self._temporal_smooth(result, self.prev_result, mask)
        
        # Update history
        self.prev_frame = frame.copy()
        self.prev_result = result.copy()
        
        return result
    
    def _propagate_mask(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Propagate mask using optical flow.
        
        Args:
            prev_frame: Previous frame
            curr_frame: Current frame
            mask: Current mask
        
        Returns:
            Propagated mask
        """
        # Convert to grayscale
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        
        # Compute optical flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        # Warp mask using flow
        h, w = mask.shape
        flow_map = np.column_stack([
            (np.arange(w) + flow[:, :, 0].flatten()).flatten(),
            (np.arange(h).repeat(w) + flow[:, :, 1].flatten()).flatten()
        ])
        
        flow_map = flow_map.reshape(h, w, 2).astype(np.float32)
        
        warped_mask = cv2.remap(
            mask,
            flow_map[:, :, 0],
            flow_map[:, :, 1],
            cv2.INTER_LINEAR
        )
        
        # Combine with current mask
        combined_mask = np.maximum(mask, warped_mask)
        
        return combined_mask
    
    def _temporal_smooth(
        self,
        curr_result: np.ndarray,
        prev_result: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Apply temporal smoothing using exponential moving average.
        
        Args:
            curr_result: Current frame result
            prev_result: Previous frame result
            mask: Inpainting mask
        
        Returns:
            Smoothed result
        """
        alpha = self.temporal_smoothing
        
        # Apply EMA only in masked regions
        mask_3ch = np.expand_dims(mask > 127, axis=2).astype(float) / 255.0
        
        smoothed = (
            alpha * curr_result +
            (1 - alpha) * prev_result
        ) * mask_3ch + curr_result * (1 - mask_3ch)
        
        return smoothed.astype(np.uint8)
    
    def reset(self):
        """Reset temporal history."""
        self.prev_frame = None
        self.prev_result = None

"""
Canvas Widget for NeuralErase Pro

Interactive canvas for displaying and editing images with:
- Image display with zoom and pan
- Mouse event handling for drawing masks
- Real-time preview of edits
- Split-view comparison mode
"""

import numpy as np
from typing import Optional, Tuple
from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt5.QtGui import (
    QPainter, QImage, QPixmap, QPen, QColor, 
    QWheelEvent, QMouseEvent, QPaintEvent
)


class Canvas(QWidget):
    """
    Interactive canvas widget for image display and editing.
    
    Features:
    - Display images with zoom and pan
    - Mouse event handling for masking tools
    - Real-time mask overlay
    - Split-view comparison
    - Smooth rendering with anti-aliasing
    """
    
    # Signals
    mouse_pressed = pyqtSignal(QPoint)
    mouse_moved = pyqtSignal(QPoint)
    mouse_released = pyqtSignal(QPoint)
    zoom_changed = pyqtSignal(float)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # State
        self.image: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.result: Optional[np.ndarray] = None
        
        # Display state
        self.zoom_level = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 10.0
        self.pan_offset = QPoint(0, 0)
        
        # Interaction state
        self.is_panning = False
        self.is_drawing = False
        self.last_mouse_pos = QPoint()
        self.pan_start_pos = QPoint()
        
        # View mode
        self.view_mode = "split"  # "original", "mask", "result", "split", "difference"
        self.show_mask_overlay = True
        self.mask_opacity = 0.5
        
        # Cached pixmaps for performance
        self._image_pixmap: Optional[QPixmap] = None
        self._mask_pixmap: Optional[QPixmap] = None
        self._result_pixmap: Optional[QPixmap] = None
        
        # Widget settings
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        
        # Background
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(self.backgroundRole(), QColor("#252525"))
        self.setPalette(palette)
    
    def set_image(self, image: np.ndarray):
        """
        Set the image to display.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
        """
        self.image = image.copy()
        self._image_pixmap = self._numpy_to_pixmap(image)
        
        # Reset view
        self.fit_to_window()
        self.update()
    
    def set_mask(self, mask: np.ndarray):
        """
        Set the mask overlay.
        
        Args:
            mask: Binary mask as numpy array (H, W) or (H, W, 1)
        """
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        
        self.mask = mask.copy()
        
        # Create colored mask overlay (red with transparency)
        mask_colored = np.zeros((*mask.shape, 4), dtype=np.uint8)
        mask_colored[mask > 0] = [255, 0, 0, int(255 * self.mask_opacity)]
        
        self._mask_pixmap = self._numpy_to_pixmap(mask_colored, has_alpha=True)
        self.update()
    
    def set_result(self, result: np.ndarray):
        """
        Set the inpainting result.
        
        Args:
            result: RGB result image as numpy array (H, W, 3)
        """
        self.result = result.copy()
        self._result_pixmap = self._numpy_to_pixmap(result)
        self.update()
    
    def set_view_mode(self, mode: str):
        """
        Set the view mode.
        
        Args:
            mode: One of "original", "mask", "result", "split", "difference"
        """
        self.view_mode = mode
        self.update()
    
    def set_mask_opacity(self, opacity: float):
        """Set mask overlay opacity (0.0 to 1.0)."""
        self.mask_opacity = np.clip(opacity, 0.0, 1.0)
        if self.mask is not None:
            self.set_mask(self.mask)
    
    def zoom_in(self):
        """Zoom in by 20%."""
        self.set_zoom(self.zoom_level * 1.2)
    
    def zoom_out(self):
        """Zoom out by 20%."""
        self.set_zoom(self.zoom_level / 1.2)
    
    def set_zoom(self, zoom: float):
        """Set zoom level."""
        old_zoom = self.zoom_level
        self.zoom_level = np.clip(zoom, self.min_zoom, self.max_zoom)
        
        if old_zoom != self.zoom_level:
            # Adjust pan to zoom towards center
            center = QPoint(self.width() // 2, self.height() // 2)
            zoom_factor = self.zoom_level / old_zoom
            self.pan_offset = QPoint(
                int((self.pan_offset.x() - center.x()) * zoom_factor + center.x()),
                int((self.pan_offset.y() - center.y()) * zoom_factor + center.y())
            )
            
            self.zoom_changed.emit(self.zoom_level)
            self.update()
    
    def fit_to_window(self):
        """Fit image to window size."""
        if self.image is None:
            return
        
        h, w = self.image.shape[:2]
        widget_w, widget_h = self.width(), self.height()
        
        # Calculate zoom to fit
        zoom_w = widget_w / w
        zoom_h = widget_h / h
        self.zoom_level = min(zoom_w, zoom_h) * 0.95  # 95% to add padding
        
        # Center image
        self.pan_offset = QPoint(
            (widget_w - int(w * self.zoom_level)) // 2,
            (widget_h - int(h * self.zoom_level)) // 2
        )
        
        self.zoom_changed.emit(self.zoom_level)
        self.update()
    
    def reset_view(self):
        """Reset zoom and pan to default."""
        self.zoom_level = 1.0
        self.pan_offset = QPoint(0, 0)
        self.zoom_changed.emit(self.zoom_level)
        self.update()
    
    def screen_to_image_coords(self, screen_pos: QPoint) -> Optional[Tuple[int, int]]:
        """
        Convert screen coordinates to image coordinates.
        
        Args:
            screen_pos: Position in widget coordinates
            
        Returns:
            (x, y) in image coordinates, or None if outside image
        """
        if self.image is None:
            return None
        
        # Account for pan and zoom
        image_x = int((screen_pos.x() - self.pan_offset.x()) / self.zoom_level)
        image_y = int((screen_pos.y() - self.pan_offset.y()) / self.zoom_level)
        
        h, w = self.image.shape[:2]
        if 0 <= image_x < w and 0 <= image_y < h:
            return (image_x, image_y)
        
        return None
    
    def image_to_screen_coords(self, image_x: int, image_y: int) -> QPoint:
        """Convert image coordinates to screen coordinates."""
        screen_x = int(image_x * self.zoom_level + self.pan_offset.x())
        screen_y = int(image_y * self.zoom_level + self.pan_offset.y())
        return QPoint(screen_x, screen_y)
    
    def paintEvent(self, event: QPaintEvent):
        """Paint the canvas."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # Draw background
        painter.fillRect(self.rect(), QColor("#252525"))
        
        if self.image is None:
            # Draw placeholder text
            painter.setPen(QColor("#666666"))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "No image loaded\n\nUse File > Open to load an image"
            )
            return
        
        # Calculate display rectangle
        h, w = self.image.shape[:2]
        display_w = int(w * self.zoom_level)
        display_h = int(h * self.zoom_level)
        display_rect = QRect(
            self.pan_offset.x(),
            self.pan_offset.y(),
            display_w,
            display_h
        )
        
        # Draw based on view mode
        if self.view_mode == "original":
            self._draw_original(painter, display_rect)
        elif self.view_mode == "mask":
            self._draw_mask_only(painter, display_rect)
        elif self.view_mode == "result":
            self._draw_result(painter, display_rect)
        elif self.view_mode == "split":
            self._draw_split_view(painter, display_rect)
        elif self.view_mode == "difference":
            self._draw_difference(painter, display_rect)
        
        # Draw zoom indicator
        self._draw_zoom_indicator(painter)
    
    def _draw_original(self, painter: QPainter, rect: QRect):
        """Draw original image with mask overlay."""
        if self._image_pixmap:
            painter.drawPixmap(rect, self._image_pixmap)
        
        if self.show_mask_overlay and self._mask_pixmap:
            painter.drawPixmap(rect, self._mask_pixmap)
    
    def _draw_mask_only(self, painter: QPainter, rect: QRect):
        """Draw mask only."""
        # Draw white background
        painter.fillRect(rect, Qt.white)
        
        if self._mask_pixmap:
            painter.drawPixmap(rect, self._mask_pixmap)
    
    def _draw_result(self, painter: QPainter, rect: QRect):
        """Draw inpainting result."""
        if self._result_pixmap:
            painter.drawPixmap(rect, self._result_pixmap)
        elif self._image_pixmap:
            # Show original if no result yet
            painter.drawPixmap(rect, self._image_pixmap)
    
    def _draw_split_view(self, painter: QPainter, rect: QRect):
        """Draw split view (original left, result right)."""
        mid_x = rect.x() + rect.width() // 2
        
        # Draw original on left
        if self._image_pixmap:
            left_rect = QRect(rect.x(), rect.y(), rect.width() // 2, rect.height())
            painter.setClipRect(left_rect)
            painter.drawPixmap(rect, self._image_pixmap)
            
            if self.show_mask_overlay and self._mask_pixmap:
                painter.drawPixmap(rect, self._mask_pixmap)
        
        # Draw result on right
        if self._result_pixmap:
            right_rect = QRect(mid_x, rect.y(), rect.width() // 2, rect.height())
            painter.setClipRect(right_rect)
            painter.drawPixmap(rect, self._result_pixmap)
        
        # Draw divider line
        painter.setClipping(False)
        painter.setPen(QPen(QColor("#2196F3"), 2))
        painter.drawLine(mid_x, rect.y(), mid_x, rect.y() + rect.height())
    
    def _draw_difference(self, painter: QPainter, rect: QRect):
        """Draw difference between original and result."""
        if self.result is not None and self.image is not None:
            # Calculate difference
            diff = np.abs(self.image.astype(float) - self.result.astype(float))
            diff = (diff * 3).clip(0, 255).astype(np.uint8)  # Amplify differences
            
            diff_pixmap = self._numpy_to_pixmap(diff)
            painter.drawPixmap(rect, diff_pixmap)
        elif self._image_pixmap:
            painter.drawPixmap(rect, self._image_pixmap)
    
    def _draw_zoom_indicator(self, painter: QPainter):
        """Draw zoom level indicator."""
        zoom_text = f"{self.zoom_level * 100:.0f}%"
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(
            10, self.height() - 10,
            zoom_text
        )
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press."""
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and event.modifiers() & Qt.ControlModifier
        ):
            # Start panning
            self.is_panning = True
            self.pan_start_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.LeftButton:
            # Start drawing
            self.is_drawing = True
            self.mouse_pressed.emit(event.pos())
        
        self.last_mouse_pos = event.pos()
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move."""
        if self.is_panning:
            # Update pan offset
            delta = event.pos() - self.last_mouse_pos
            self.pan_offset += delta
            self.update()
        elif self.is_drawing:
            # Emit drawing signal
            self.mouse_moved.emit(event.pos())
        
        self.last_mouse_pos = event.pos()
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release."""
        if event.button() == Qt.MiddleButton or event.button() == Qt.LeftButton:
            if self.is_panning:
                self.is_panning = False
                self.setCursor(Qt.ArrowCursor)
            elif self.is_drawing:
                self.is_drawing = False
                self.mouse_released.emit(event.pos())
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        # Zoom towards mouse cursor
        old_zoom = self.zoom_level
        
        # Calculate zoom change
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9
        new_zoom = np.clip(
            self.zoom_level * zoom_factor,
            self.min_zoom,
            self.max_zoom
        )
        
        if new_zoom != old_zoom:
            # Zoom towards cursor position
            mouse_pos = event.pos()
            zoom_ratio = new_zoom / old_zoom
            
            self.pan_offset = QPoint(
                int((self.pan_offset.x() - mouse_pos.x()) * zoom_ratio + mouse_pos.x()),
                int((self.pan_offset.y() - mouse_pos.y()) * zoom_ratio + mouse_pos.y())
            )
            
            self.zoom_level = new_zoom
            self.zoom_changed.emit(self.zoom_level)
            self.update()
    
    def keyPressEvent(self, event):
        """Handle keyboard shortcuts."""
        if event.key() == Qt.Key_Plus or event.key() == Qt.Key_Equal:
            self.zoom_in()
        elif event.key() == Qt.Key_Minus:
            self.zoom_out()
        elif event.key() == Qt.Key_0:
            self.fit_to_window()
        elif event.key() == Qt.Key_Space:
            # Toggle panning mode
            if not self.is_panning:
                self.setCursor(Qt.OpenHandCursor)
    
    def keyReleaseEvent(self, event):
        """Handle key release."""
        if event.key() == Qt.Key_Space:
            if not self.is_panning:
                self.setCursor(Qt.ArrowCursor)
    
    @staticmethod
    def _numpy_to_pixmap(image: np.ndarray, has_alpha: bool = False) -> QPixmap:
        """
        Convert numpy array to QPixmap.
        
        Args:
            image: Image array (H, W, C)
            has_alpha: Whether image has alpha channel
            
        Returns:
            QPixmap
        """
        h, w = image.shape[:2]
        
        if has_alpha:
            # RGBA
            bytes_per_line = 4 * w
            q_image = QImage(
                image.data,
                w, h,
                bytes_per_line,
                QImage.Format_RGBA8888
            )
        else:
            # RGB
            if image.ndim == 2:
                # Grayscale
                bytes_per_line = w
                q_image = QImage(
                    image.data,
                    w, h,
                    bytes_per_line,
                    QImage.Format_Grayscale8
                )
            else:
                # RGB
                bytes_per_line = 3 * w
                q_image = QImage(
                    image.data,
                    w, h,
                    bytes_per_line,
                    QImage.Format_RGB888
                )
        
        return QPixmap.fromImage(q_image.copy())

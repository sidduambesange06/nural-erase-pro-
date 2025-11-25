"""
Test script for Canvas widget
"""

import sys
import numpy as np
from PyQt5.QtWidgets import QApplication
from src.ui.canvas import Canvas

def test_canvas():
    """Test canvas functionality."""
    app = QApplication(sys.argv)
    
    # Create canvas
    canvas = Canvas()
    
    # Create test image
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    canvas.set_image(test_image)
    
    # Create test mask
    test_mask = np.zeros((480, 640), dtype=np.uint8)
    test_mask[100:200, 100:200] = 255
    canvas.set_mask(test_mask)
    
    # Test zoom
    canvas.zoom_in()
    print(f"Zoom level after zoom_in: {canvas.zoom_level}")
    
    canvas.zoom_out()
    print(f"Zoom level after zoom_out: {canvas.zoom_level}")
    
    canvas.fit_to_window()
    print(f"Zoom level after fit_to_window: {canvas.zoom_level}")
    
    # Test view modes
    for mode in ["original", "mask", "result", "split", "difference"]:
        canvas.set_view_mode(mode)
        print(f"Set view mode to: {mode}")
    
    # Test coordinate conversion
    screen_pos = canvas.image_to_screen_coords(100, 100)
    print(f"Image (100, 100) -> Screen {screen_pos}")
    
    print("\n✓ Canvas tests passed!")
    
    return 0

if __name__ == "__main__":
    sys.exit(test_canvas())

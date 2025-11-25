"""
Test script for MainWindow with Canvas integration
"""

import sys
import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTimer
from src.ui.main_window import MainWindow

def test_main_window():
    """Test main window functionality."""
    app = QApplication(sys.argv)
    
    # Create main window
    window = MainWindow()
    
    # Test that canvas is created
    assert hasattr(window, 'canvas'), "MainWindow should have canvas attribute"
    print("✓ Canvas widget created")
    
    # Test loading an image into canvas
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    window.canvas.set_image(test_image)
    print("✓ Image loaded into canvas")
    
    # Test zoom controls
    window._zoom_in()
    print(f"✓ Zoom in: {window.canvas.zoom_level:.2f}")
    
    window._zoom_out()
    print(f"✓ Zoom out: {window.canvas.zoom_level:.2f}")
    
    window._fit_to_window()
    print(f"✓ Fit to window: {window.canvas.zoom_level:.2f}")
    
    # Test view mode changes
    window._on_view_mode_changed("Original")
    assert window.canvas.view_mode == "original"
    print("✓ View mode: Original")
    
    window._on_view_mode_changed("Split View")
    assert window.canvas.view_mode == "split"
    print("✓ View mode: Split View")
    
    # Test mask
    test_mask = np.zeros((480, 640), dtype=np.uint8)
    test_mask[100:200, 100:200] = 255
    window.canvas.set_mask(test_mask)
    print("✓ Mask set")
    
    print("\n✓ All MainWindow integration tests passed!")
    
    # Close after a short delay
    QTimer.singleShot(100, app.quit)
    
    return app.exec_()

if __name__ == "__main__":
    sys.exit(test_main_window())

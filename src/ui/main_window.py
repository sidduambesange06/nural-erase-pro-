"""
Main Window for NeuralErase Pro

Professional PyQt5 desktop application with:
- Modern dark theme with custom styling
- OpenGL-accelerated canvas for image editing
- Comprehensive menu bar and toolbars
- Dockable panels for tools, properties, and voice commands
- Real-time status bar with metrics
- Smooth animations and transitions
"""

import sys
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np

from PyQt5.QtWidgets import (
    QMainWindow, QApplication, QAction, QToolBar, QStatusBar,
    QDockWidget, QFileDialog, QMessageBox, QLabel, QWidget,
    QVBoxLayout, QHBoxLayout, QPushButton, QSlider, QSpinBox,
    QComboBox, QGroupBox, QTextEdit, QProgressBar, QSplitter,
    QScrollArea, QButtonGroup, QRadioButton, QCheckBox
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QSize, QSettings
from PyQt5.QtGui import QIcon, QKeySequence, QPalette, QColor, QFont, QPixmap

try:
    from src.ui.canvas import Canvas
except ImportError:
    from canvas import Canvas


class MainWindow(QMainWindow):
    """
    Professional main application window for NeuralErase Pro.
    
    Features:
    - Modern dark theme with custom styling
    - OpenGL-accelerated canvas for image editing
    - Comprehensive file operations (open, save, export)
    - Multiple masking tools with real-time preview
    - Dockable panels for tools, properties, and voice commands
    - Real-time metrics and GPU monitoring
    - Smooth animations and professional UX
    """
    
    # Signals
    image_loaded = pyqtSignal(np.ndarray)
    mask_updated = pyqtSignal(np.ndarray)
    inpainting_started = pyqtSignal()
    inpainting_finished = pyqtSignal(np.ndarray)
    
    def __init__(self):
        super().__init__()
        
        # State
        self.current_file: Optional[Path] = None
        self.is_modified = False
        self.current_image: Optional[np.ndarray] = None
        self.current_mask: Optional[np.ndarray] = None
        self.current_result: Optional[np.ndarray] = None
        self.current_tool = "freehand"
        
        # Configuration
        self.config = self._load_config()
        self.settings = QSettings("NeuralErase", "NeuralErase Pro")
        
        # Initialize UI
        self._apply_theme()
        self._init_ui()
        self._create_actions()
        self._create_menus()
        self._create_toolbars()
        self._create_docks()
        self._create_status_bar()
        self._setup_timers()
        self._restore_window_state()
        
        # Window properties
        window_config = self.config.get('window', {})
        self.setWindowTitle(window_config.get('title', 'NeuralErase Pro'))
        self.resize(
            window_config.get('width', 1400),
            window_config.get('height', 900)
        )
        self.setMinimumSize(
            window_config.get('min_width', 1024),
            window_config.get('min_height', 768)
        )
    
    def _load_config(self) -> Dict[str, Any]:
        """Load UI configuration from YAML file."""
        config_path = Path("config/ui_config.yaml")
        if config_path.exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def _apply_theme(self):
        """Apply modern dark theme to the application."""
        theme = self.config.get('theme', {})
        
        # Set application style
        QApplication.setStyle("Fusion")
        
        # Create dark palette
        palette = QPalette()
        bg_color = QColor(theme.get('background_color', '#1E1E1E'))
        text_color = QColor(theme.get('text_color', '#FFFFFF'))
        primary_color = QColor(theme.get('primary_color', '#2196F3'))
        secondary_color = QColor(theme.get('secondary_color', '#FFC107'))
        accent_color = QColor(theme.get('accent_color', '#4CAF50'))
        
        palette.setColor(QPalette.Window, bg_color)
        palette.setColor(QPalette.WindowText, text_color)
        palette.setColor(QPalette.Base, QColor("#252525"))
        palette.setColor(QPalette.AlternateBase, QColor("#2A2A2A"))
        palette.setColor(QPalette.ToolTipBase, text_color)
        palette.setColor(QPalette.ToolTipText, text_color)
        palette.setColor(QPalette.Text, text_color)
        palette.setColor(QPalette.Button, QColor("#2A2A2A"))
        palette.setColor(QPalette.ButtonText, text_color)
        palette.setColor(QPalette.BrightText, Qt.red)
        palette.setColor(QPalette.Link, primary_color)
        palette.setColor(QPalette.Highlight, primary_color)
        palette.setColor(QPalette.HighlightedText, Qt.black)
        
        QApplication.setPalette(palette)
        
        # Apply custom stylesheet
        stylesheet = f"""
            QMainWindow {{
                background-color: {theme.get('background_color', '#1E1E1E')};
            }}
            
            QToolBar {{
                background-color: #2A2A2A;
                border: none;
                spacing: 5px;
                padding: 5px;
            }}
            
            QToolButton {{
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 4px;
                padding: 5px;
                margin: 2px;
            }}
            
            QToolButton:hover {{
                background-color: #3A3A3A;
                border: 1px solid {theme.get('primary_color', '#2196F3')};
            }}
            
            QToolButton:pressed {{
                background-color: {theme.get('primary_color', '#2196F3')};
            }}
            
            QToolButton:checked {{
                background-color: {theme.get('primary_color', '#2196F3')};
                border: 1px solid {theme.get('accent_color', '#4CAF50')};
            }}
            
            QDockWidget {{
                titlebar-close-icon: url(close.png);
                titlebar-normal-icon: url(float.png);
                border: 1px solid #3A3A3A;
            }}
            
            QDockWidget::title {{
                background-color: #2A2A2A;
                padding: 6px;
                border-bottom: 1px solid #3A3A3A;
            }}
            
            QPushButton {{
                background-color: {theme.get('primary_color', '#2196F3')};
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
            }}
            
            QPushButton:hover {{
                background-color: #1976D2;
            }}
            
            QPushButton:pressed {{
                background-color: #0D47A1;
            }}
            
            QPushButton:disabled {{
                background-color: #3A3A3A;
                color: #666666;
            }}
            
            QSlider::groove:horizontal {{
                border: 1px solid #3A3A3A;
                height: 6px;
                background: #2A2A2A;
                border-radius: 3px;
            }}
            
            QSlider::handle:horizontal {{
                background: {theme.get('primary_color', '#2196F3')};
                border: 1px solid {theme.get('accent_color', '#4CAF50')};
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }}
            
            QSlider::handle:horizontal:hover {{
                background: {theme.get('accent_color', '#4CAF50')};
            }}
            
            QComboBox {{
                background-color: #2A2A2A;
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                padding: 5px;
                min-width: 100px;
            }}
            
            QComboBox:hover {{
                border: 1px solid {theme.get('primary_color', '#2196F3')};
            }}
            
            QComboBox::drop-down {{
                border: none;
            }}
            
            QSpinBox {{
                background-color: #2A2A2A;
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                padding: 5px;
            }}
            
            QSpinBox:hover {{
                border: 1px solid {theme.get('primary_color', '#2196F3')};
            }}
            
            QGroupBox {{
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
            }}
            
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
            
            QStatusBar {{
                background-color: #2A2A2A;
                border-top: 1px solid #3A3A3A;
            }}
            
            QProgressBar {{
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                text-align: center;
                background-color: #2A2A2A;
            }}
            
            QProgressBar::chunk {{
                background-color: {theme.get('accent_color', '#4CAF50')};
                border-radius: 3px;
            }}
            
            QTextEdit {{
                background-color: #252525;
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                padding: 5px;
            }}
            
            QScrollBar:vertical {{
                border: none;
                background: #2A2A2A;
                width: 12px;
                margin: 0;
            }}
            
            QScrollBar::handle:vertical {{
                background: #3A3A3A;
                min-height: 20px;
                border-radius: 6px;
            }}
            
            QScrollBar::handle:vertical:hover {{
                background: {theme.get('primary_color', '#2196F3')};
            }}
            
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
        """
        
        QApplication.instance().setStyleSheet(stylesheet)
    
    def _init_ui(self):
        """Initialize the main UI components."""
        # Create central widget with canvas
        central_widget = QWidget()
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        
        # Create Canvas widget
        self.canvas = Canvas()
        self.canvas.setMinimumSize(800, 600)
        
        # Connect canvas signals
        self.canvas.mouse_pressed.connect(self._on_canvas_mouse_pressed)
        self.canvas.mouse_moved.connect(self._on_canvas_mouse_moved)
        self.canvas.mouse_released.connect(self._on_canvas_mouse_released)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        
        central_layout.addWidget(self.canvas)
        self.setCentralWidget(central_widget)
    
    def _create_actions(self):
        """Create menu and toolbar actions."""
        # File actions
        self.new_action = QAction("&New", self)
        self.new_action.setShortcut(QKeySequence.New)
        self.new_action.setStatusTip("Create a new project")
        self.new_action.triggered.connect(self.new_project)
        
        self.open_action = QAction("&Open...", self)
        self.open_action.setShortcut(QKeySequence.Open)
        self.open_action.setStatusTip("Open an existing project")
        self.open_action.triggered.connect(self.open_project)
        
        self.save_action = QAction("&Save", self)
        self.save_action.setShortcut(QKeySequence.Save)
        self.save_action.setStatusTip("Save the current project")
        self.save_action.triggered.connect(self.save_project)
        
        self.save_as_action = QAction("Save &As...", self)
        self.save_as_action.setShortcut(QKeySequence.SaveAs)
        self.save_as_action.setStatusTip("Save the project with a new name")
        self.save_as_action.triggered.connect(self.save_project_as)
        
        self.export_action = QAction("&Export Image...", self)
        self.export_action.setShortcut("Ctrl+E")
        self.export_action.setStatusTip("Export the result as an image")
        self.export_action.triggered.connect(self.export_image)
        
        self.exit_action = QAction("E&xit", self)
        self.exit_action.setShortcut(QKeySequence.Quit)
        self.exit_action.setStatusTip("Exit the application")
        self.exit_action.triggered.connect(self.close)
        
        # Edit actions
        self.undo_action = QAction("&Undo", self)
        self.undo_action.setShortcut(QKeySequence.Undo)
        self.undo_action.setStatusTip("Undo the last action")
        self.undo_action.setEnabled(False)
        
        self.redo_action = QAction("&Redo", self)
        self.redo_action.setShortcut(QKeySequence.Redo)
        self.redo_action.setStatusTip("Redo the last undone action")
        self.redo_action.setEnabled(False)
        
        # View actions
        self.zoom_in_action = QAction("Zoom &In", self)
        self.zoom_in_action.setShortcut(QKeySequence.ZoomIn)
        self.zoom_in_action.setStatusTip("Zoom in")
        self.zoom_in_action.triggered.connect(self._zoom_in)
        
        self.zoom_out_action = QAction("Zoom &Out", self)
        self.zoom_out_action.setShortcut(QKeySequence.ZoomOut)
        self.zoom_out_action.setStatusTip("Zoom out")
        self.zoom_out_action.triggered.connect(self._zoom_out)
        
        self.fit_to_window_action = QAction("&Fit to Window", self)
        self.fit_to_window_action.setShortcut("Ctrl+0")
        self.fit_to_window_action.setStatusTip("Fit image to window")
        self.fit_to_window_action.triggered.connect(self._fit_to_window)
        
        # Process actions
        self.inpaint_action = QAction("&Inpaint", self)
        self.inpaint_action.setShortcut("Ctrl+I")
        self.inpaint_action.setStatusTip("Run inpainting on masked regions")
        self.inpaint_action.setEnabled(False)
        
        self.auto_detect_action = QAction("&Auto Detect Objects", self)
        self.auto_detect_action.setShortcut("Ctrl+D")
        self.auto_detect_action.setStatusTip("Automatically detect objects")
        self.auto_detect_action.setEnabled(False)
        
        # Settings action
        self.settings_action = QAction("&Settings...", self)
        self.settings_action.setShortcut("Ctrl+,")
        self.settings_action.setStatusTip("Open settings dialog")
        self.settings_action.triggered.connect(self.show_settings)
        
        # Help actions
        self.about_action = QAction("&About", self)
        self.about_action.setStatusTip("About NeuralErase Pro")
        self.about_action.triggered.connect(self.show_about)
    
    def _create_menus(self):
        """Create the menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.new_action)
        file_menu.addAction(self.open_action)
        file_menu.addSeparator()
        file_menu.addAction(self.save_action)
        file_menu.addAction(self.save_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.settings_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        view_menu.addAction(self.zoom_in_action)
        view_menu.addAction(self.zoom_out_action)
        view_menu.addAction(self.fit_to_window_action)
        
        # Process menu
        process_menu = menubar.addMenu("&Process")
        process_menu.addAction(self.inpaint_action)
        process_menu.addAction(self.auto_detect_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        help_menu.addAction(self.about_action)
    
    def _create_toolbars(self):
        """Create professional toolbars with icons and tool buttons."""
        # Main toolbar
        main_toolbar = QToolBar("Main Toolbar")
        main_toolbar.setObjectName("MainToolbar")
        main_toolbar.setMovable(False)
        main_toolbar.setIconSize(QSize(24, 24))
        main_toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.addToolBar(Qt.TopToolBarArea, main_toolbar)
        
        main_toolbar.addAction(self.open_action)
        main_toolbar.addAction(self.save_action)
        main_toolbar.addSeparator()
        main_toolbar.addAction(self.undo_action)
        main_toolbar.addAction(self.redo_action)
        main_toolbar.addSeparator()
        main_toolbar.addAction(self.inpaint_action)
        main_toolbar.addAction(self.auto_detect_action)
        main_toolbar.addSeparator()
        
        # Add view mode selector
        main_toolbar.addWidget(QLabel("  View: "))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(["Original", "Mask", "Result", "Split View", "Difference"])
        self.view_mode_combo.setCurrentText("Split View")
        self.view_mode_combo.setMinimumWidth(120)
        self.view_mode_combo.currentTextChanged.connect(self._on_view_mode_changed)
        main_toolbar.addWidget(self.view_mode_combo)
        
        main_toolbar.addSeparator()
        
        # Add inpainting mode selector
        main_toolbar.addWidget(QLabel("  Mode: "))
        self.inpaint_mode_combo = QComboBox()
        self.inpaint_mode_combo.addItems(["Fast", "Balanced", "Quality"])
        self.inpaint_mode_combo.setCurrentText("Balanced")
        self.inpaint_mode_combo.setMinimumWidth(100)
        main_toolbar.addWidget(self.inpaint_mode_combo)
        
        # Tools toolbar (left side)
        tools_toolbar = QToolBar("Tools")
        tools_toolbar.setObjectName("ToolsToolbar")
        tools_toolbar.setMovable(False)
        tools_toolbar.setIconSize(QSize(32, 32))
        tools_toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.LeftToolBarArea, tools_toolbar)
        
        # Create tool button group for exclusive selection
        self.tool_button_group = QButtonGroup(self)
        self.tool_button_group.setExclusive(True)
        
        # Freehand brush tool
        self.freehand_action = QAction("Freehand", self)
        self.freehand_action.setCheckable(True)
        self.freehand_action.setChecked(True)
        self.freehand_action.setStatusTip("Freehand brush tool")
        self.freehand_action.triggered.connect(lambda: self._set_tool("freehand"))
        tools_toolbar.addAction(self.freehand_action)
        
        # Smart selection tool
        self.smart_select_action = QAction("Smart Select", self)
        self.smart_select_action.setCheckable(True)
        self.smart_select_action.setStatusTip("Edge-aware smart selection")
        self.smart_select_action.triggered.connect(lambda: self._set_tool("smart_select"))
        tools_toolbar.addAction(self.smart_select_action)
        
        # Magic wand tool
        self.magic_wand_action = QAction("Magic Wand", self)
        self.magic_wand_action.setCheckable(True)
        self.magic_wand_action.setStatusTip("Color-based magic wand selection")
        self.magic_wand_action.triggered.connect(lambda: self._set_tool("magic_wand"))
        tools_toolbar.addAction(self.magic_wand_action)
        
        # Polygon lasso tool
        self.polygon_action = QAction("Polygon", self)
        self.polygon_action.setCheckable(True)
        self.polygon_action.setStatusTip("Polygon lasso tool")
        self.polygon_action.triggered.connect(lambda: self._set_tool("polygon"))
        tools_toolbar.addAction(self.polygon_action)
        
        # Rectangle tool
        self.rectangle_action = QAction("Rectangle", self)
        self.rectangle_action.setCheckable(True)
        self.rectangle_action.setStatusTip("Rectangle selection")
        self.rectangle_action.triggered.connect(lambda: self._set_tool("rectangle"))
        tools_toolbar.addAction(self.rectangle_action)
        
        # Ellipse tool
        self.ellipse_action = QAction("Ellipse", self)
        self.ellipse_action.setCheckable(True)
        self.ellipse_action.setStatusTip("Ellipse selection")
        self.ellipse_action.triggered.connect(lambda: self._set_tool("ellipse"))
        tools_toolbar.addAction(self.ellipse_action)
        
        tools_toolbar.addSeparator()
        
        # Clear mask action
        self.clear_mask_action = QAction("Clear Mask", self)
        self.clear_mask_action.setStatusTip("Clear the current mask")
        self.clear_mask_action.triggered.connect(self._clear_mask)
        tools_toolbar.addAction(self.clear_mask_action)
    
    def _set_tool(self, tool_name: str):
        """Set the current masking tool."""
        self.current_tool = tool_name
        self.status_label.setText(f"Tool: {tool_name.replace('_', ' ').title()}")
        
        # Update checked state
        tool_actions = {
            "freehand": self.freehand_action,
            "smart_select": self.smart_select_action,
            "magic_wand": self.magic_wand_action,
            "polygon": self.polygon_action,
            "rectangle": self.rectangle_action,
            "ellipse": self.ellipse_action
        }
        
        for name, action in tool_actions.items():
            action.setChecked(name == tool_name)
    
    def _clear_mask(self):
        """Clear the current mask."""
        if self.current_mask is not None:
            self.current_mask = None
            self.mask_updated.emit(np.zeros((1, 1), dtype=np.uint8))
            self.status_label.setText("Mask cleared")
    
    def _create_docks(self):
        """Create dockable panels."""
        # Tools panel
        tools_dock = QDockWidget("Tools", self)
        tools_dock.setObjectName("ToolsDock")
        tools_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        # TODO: Add tools widget
        self.addDockWidget(Qt.LeftDockWidgetArea, tools_dock)
        
        # Properties panel
        properties_dock = QDockWidget("Properties", self)
        properties_dock.setObjectName("PropertiesDock")
        properties_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        # TODO: Add properties widget
        self.addDockWidget(Qt.RightDockWidgetArea, properties_dock)
        
        # Voice panel
        voice_dock = QDockWidget("Voice Commands", self)
        voice_dock.setObjectName("VoiceCommandsDock")
        voice_dock.setAllowedAreas(Qt.BottomDockWidgetArea)
        # TODO: Add voice panel widget
        self.addDockWidget(Qt.BottomDockWidgetArea, voice_dock)
    
    def _create_status_bar(self):
        """Create the status bar."""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        # Status labels
        self.status_label = QLabel("Ready")
        self.status_bar.addWidget(self.status_label)
        
        self.metrics_label = QLabel("")
        self.status_bar.addPermanentWidget(self.metrics_label)
        
        self.fps_label = QLabel("FPS: --")
        self.status_bar.addPermanentWidget(self.fps_label)
        
        self.gpu_label = QLabel("GPU: --")
        self.status_bar.addPermanentWidget(self.gpu_label)
    
    def _setup_timers(self):
        """Setup periodic timers for updates."""
        # TODO: Add timers for GPU monitoring, etc.
        pass
    
    def _restore_window_state(self):
        """Restore window state from settings."""
        # Restore geometry
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
        
        # Restore window state (docks, toolbars)
        state = self.settings.value("windowState")
        if state:
            self.restoreState(state)
    
    # File operations
    def new_project(self):
        """Create a new project."""
        if self.is_modified:
            reply = QMessageBox.question(
                self, "Save Changes?",
                "Do you want to save changes to the current project?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            if reply == QMessageBox.Save:
                self.save_project()
            elif reply == QMessageBox.Cancel:
                return
        
        # TODO: Reset canvas and state
        self.current_file = None
        self.is_modified = False
        self.setWindowTitle("NeuralErase Pro - Untitled")
        self.status_label.setText("New project created")
    
    def open_project(self):
        """Open an existing project."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Project",
            str(Path.home()),
            "NeuralErase Projects (*.nep);;All Files (*.*)"
        )
        
        if file_path:
            # TODO: Load project file
            self.current_file = Path(file_path)
            self.is_modified = False
            self.setWindowTitle(f"NeuralErase Pro - {self.current_file.name}")
            self.status_label.setText(f"Opened: {self.current_file.name}")
    
    def save_project(self):
        """Save the current project."""
        if self.current_file is None:
            self.save_project_as()
        else:
            # TODO: Save project file
            self.is_modified = False
            self.status_label.setText(f"Saved: {self.current_file.name}")
    
    def save_project_as(self):
        """Save the project with a new name."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Project As",
            str(Path.home()),
            "NeuralErase Projects (*.nep)"
        )
        
        if file_path:
            self.current_file = Path(file_path)
            self.save_project()
    
    def export_image(self):
        """Export the result as an image."""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Image",
            str(Path.home()),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;All Files (*.*)"
        )
        
        if file_path:
            # TODO: Export image
            self.status_label.setText(f"Exported: {Path(file_path).name}")
    
    def show_settings(self):
        """Show the settings dialog."""
        # TODO: Implement settings dialog
        QMessageBox.information(self, "Settings", "Settings dialog not yet implemented")
    
    def show_about(self):
        """Show the about dialog."""
        QMessageBox.about(
            self, "About NeuralErase Pro",
            "<h3>NeuralErase Pro</h3>"
            "<p>Advanced AI-powered object removal for images and videos</p>"
            "<p>Version 1.0.0</p>"
            "<p>Built with PyTorch and PyQt5</p>"
        )
    
    def update_metrics(self, psnr: float, ssim: float):
        """Update the metrics display."""
        self.metrics_label.setText(f"PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")
    
    def update_fps(self, fps: float):
        """Update the FPS counter."""
        self.fps_label.setText(f"FPS: {fps:.1f}")
    
    def update_gpu_memory(self, used_mb: float, total_mb: float):
        """Update GPU memory usage."""
        self.gpu_label.setText(f"GPU: {used_mb:.0f}/{total_mb:.0f} MB")
    
    def closeEvent(self, event):
        """Handle window close event."""
        if self.is_modified:
            reply = QMessageBox.question(
                self, "Save Changes?",
                "Do you want to save changes before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            if reply == QMessageBox.Save:
                self.save_project()
                event.accept()
            elif reply == QMessageBox.Discard:
                event.accept()
            else:
                event.ignore()
        else:
            # Save window state
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("windowState", self.saveState())
            event.accept()
    
    # Canvas event handlers
    def _on_canvas_mouse_pressed(self, pos):
        """Handle canvas mouse press."""
        # TODO: Implement masking tool interaction
        pass
    
    def _on_canvas_mouse_moved(self, pos):
        """Handle canvas mouse move."""
        # TODO: Implement masking tool interaction
        pass
    
    def _on_canvas_mouse_released(self, pos):
        """Handle canvas mouse release."""
        # TODO: Implement masking tool interaction
        pass
    
    def _on_zoom_changed(self, zoom_level):
        """Handle zoom level change."""
        self.status_label.setText(f"Zoom: {zoom_level * 100:.0f}%")
    
    def _on_view_mode_changed(self, mode_text):
        """Handle view mode change."""
        mode_map = {
            "Original": "original",
            "Mask": "mask",
            "Result": "result",
            "Split View": "split",
            "Difference": "difference"
        }
        mode = mode_map.get(mode_text, "split")
        self.canvas.set_view_mode(mode)
        self.status_label.setText(f"View mode: {mode_text}")
    
    # Zoom controls
    def _zoom_in(self):
        """Zoom in."""
        self.canvas.zoom_in()
    
    def _zoom_out(self):
        """Zoom out."""
        self.canvas.zoom_out()
    
    def _fit_to_window(self):
        """Fit image to window."""
        self.canvas.fit_to_window()


def main():
    """Run the application."""
    app = QApplication(sys.argv)
    app.setApplicationName("NeuralErase Pro")
    app.setOrganizationName("NeuralErase")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

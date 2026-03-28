from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ifs_animator.geometry import ShapeSettings, TransformSettings, build_ifs_geometry
from ifs_animator.preview import PreviewSettings, StereoPreviewWidget


@dataclass(frozen=True)
class AnimationSettings:
    frames: int
    scale_step: tuple[float, float, float]
    rotation_step: tuple[float, float, float]
    iteration_step: int


@dataclass(frozen=True)
class CameraSettings:
    center: tuple[float, float, float]
    distance: float
    elevation: float
    azimuth: float


@dataclass(frozen=True)
class RenderJobSettings:
    start_frame: int
    end_frame: int
    fps: int
    codec: str
    sequence_pattern: str


class RenderSettingsDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: QtWidgets.QWidget,
        total_frames: int,
        default_fps: int,
        sequence_pattern: str,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Render Settings")

        layout = QtWidgets.QFormLayout(self)

        self.start_frame = QtWidgets.QSpinBox()
        self.start_frame.setRange(0, max(0, total_frames - 1))
        self.start_frame.setValue(0)
        self.end_frame = QtWidgets.QSpinBox()
        self.end_frame.setRange(0, max(0, total_frames - 1))
        self.end_frame.setValue(max(0, total_frames - 1))
        self.fps_spin = QtWidgets.QSpinBox()
        self.fps_spin.setRange(1, 120)
        self.fps_spin.setValue(default_fps)
        self.codec_combo = QtWidgets.QComboBox()
        self.codec_combo.addItems(["libx264", "mpeg4", "libx265"])
        self.pattern_edit = QtWidgets.QLineEdit(sequence_pattern)

        layout.addRow("Start Frame", self.start_frame)
        layout.addRow("End Frame", self.end_frame)
        layout.addRow("FPS", self.fps_spin)
        layout.addRow("Video Codec", self.codec_combo)
        layout.addRow("Sequence Pattern", self.pattern_edit)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def settings(self) -> RenderJobSettings:
        start_frame = min(self.start_frame.value(), self.end_frame.value())
        end_frame = max(self.start_frame.value(), self.end_frame.value())
        return RenderJobSettings(
            start_frame=start_frame,
            end_frame=end_frame,
            fps=self.fps_spin.value(),
            codec=self.codec_combo.currentText(),
            sequence_pattern=self.pattern_edit.text().strip() or "frame_{frame:04d}.png",
        )


class StereoWindowDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: QtWidgets.QWidget,
        current_mode: str,
        current_value: float,
        border_enabled: bool,
        border_thickness: float,
        outline_enabled: bool,
        outline_thickness: float,
        crop_enabled: bool,
        render_preview,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Stereo Window Adjustment")
        self.resize(980, 720)
        self._current_mode = current_mode
        self._render_preview = render_preview
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(60)
        self._refresh_timer.timeout.connect(self._refresh_previews)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        controls = QtWidgets.QHBoxLayout()
        self.value_spin = QtWidgets.QDoubleSpinBox()
        self.value_spin.setRange(-20.0, 20.0)
        self.value_spin.setDecimals(1)
        self.value_spin.setSingleStep(0.1)
        self.value_spin.setValue(current_value)
        controls.addWidget(QtWidgets.QLabel("Stereo Window %"))
        controls.addWidget(self.value_spin)
        self.border_checkbox = QtWidgets.QCheckBox("White Border")
        self.border_checkbox.setChecked(border_enabled)
        controls.addWidget(self.border_checkbox)
        self.border_spin = QtWidgets.QDoubleSpinBox()
        self.border_spin.setRange(0.1, 10.0)
        self.border_spin.setDecimals(2)
        self.border_spin.setSingleStep(0.1)
        self.border_spin.setValue(border_thickness)
        controls.addWidget(self.border_spin)
        self.outline_checkbox = QtWidgets.QCheckBox("Black Outline")
        self.outline_checkbox.setChecked(outline_enabled)
        controls.addWidget(self.outline_checkbox)
        self.outline_spin = QtWidgets.QDoubleSpinBox()
        self.outline_spin.setRange(0.1, 10.0)
        self.outline_spin.setDecimals(2)
        self.outline_spin.setSingleStep(0.1)
        self.outline_spin.setValue(outline_thickness)
        controls.addWidget(self.outline_spin)
        self.crop_checkbox = QtWidgets.QCheckBox("Crop Window")
        self.crop_checkbox.setChecked(crop_enabled)
        controls.addWidget(self.crop_checkbox)
        controls.addStretch()
        layout.addLayout(controls)

        preview_layout = QtWidgets.QHBoxLayout()
        preview_layout.setSpacing(12)
        self.stereo_label = QtWidgets.QLabel()
        self.stereo_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.stereo_label.setStyleSheet("QLabel { background: #111317; border: 1px solid #2d333b; }")
        self.stereo_label.setMinimumSize(340, 220)
        self.anaglyph_label = QtWidgets.QLabel()
        self.anaglyph_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.anaglyph_label.setStyleSheet("QLabel { background: #111317; border: 1px solid #2d333b; }")
        self.anaglyph_label.setMinimumSize(340, 220)
        preview_layout.addWidget(self.stereo_label, 1)
        preview_layout.addWidget(self.anaglyph_label, 1)
        layout.addLayout(preview_layout, 1)

        self.mode_note = QtWidgets.QLabel("")
        layout.addWidget(self.mode_note)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.value_spin.valueChanged.connect(lambda _value: self._refresh_timer.start())
        self.border_checkbox.stateChanged.connect(lambda _value: self._refresh_timer.start())
        self.border_checkbox.stateChanged.connect(self._update_control_states)
        self.border_spin.valueChanged.connect(lambda _value: self._refresh_timer.start())
        self.outline_checkbox.stateChanged.connect(lambda _value: self._refresh_timer.start())
        self.outline_checkbox.stateChanged.connect(self._update_control_states)
        self.outline_spin.valueChanged.connect(lambda _value: self._refresh_timer.start())
        self.crop_checkbox.stateChanged.connect(lambda _value: self._refresh_timer.start())
        self._update_control_states()
        self._refresh_previews()

    def stereo_window_value(self) -> float:
        return float(self.value_spin.value())

    def border_enabled(self) -> bool:
        return self.border_checkbox.isChecked()

    def border_thickness(self) -> float:
        return float(self.border_spin.value())

    def outline_enabled(self) -> bool:
        return self.outline_checkbox.isChecked()

    def outline_thickness(self) -> float:
        return float(self.outline_spin.value())

    def crop_enabled(self) -> bool:
        return self.crop_checkbox.isChecked()

    def _update_control_states(self) -> None:
        self.border_spin.setEnabled(self.border_checkbox.isChecked())
        self.outline_spin.setEnabled(self.outline_checkbox.isChecked())

    def _set_label_image(self, label: QtWidgets.QLabel, image: QtGui.QImage) -> None:
        canvas = QtGui.QPixmap(label.size())
        canvas.fill(QtGui.QColor("#050607"))
        target_width = max(1, int(label.width() * 0.82))
        target_height = max(1, int(label.height() * 0.82))
        pixmap = QtGui.QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            QtCore.QSize(target_width, target_height),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        painter = QtGui.QPainter(canvas)
        x = max(0, (label.width() - scaled.width()) // 2)
        y = max(0, (label.height() - scaled.height()) // 2)
        painter.drawPixmap(x, y, scaled)
        painter.end()
        label.setPixmap(canvas)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh_timer.start()

    def _refresh_previews(self) -> None:
        value = self.value_spin.value()
        if self._current_mode == "Anaglyph":
            self.stereo_label.hide()
            self.anaglyph_label.show()
            self.mode_note.setText("Anaglyph mode: only the anaglyph preview is shown.")
        else:
            self.stereo_label.show()
            self.anaglyph_label.show()
            self.mode_note.setText(f"Selected stereo mode: {self._current_mode}  |  Reference view: Anaglyph")

        if self._current_mode != "Anaglyph":
            stereo_image = self._render_preview(
                self._current_mode,
                value,
                self.border_checkbox.isChecked(),
                self.border_spin.value(),
                self.outline_checkbox.isChecked(),
                self.outline_spin.value(),
                self.crop_checkbox.isChecked(),
            )
            self._set_label_image(self.stereo_label, stereo_image)
        anaglyph_image = self._render_preview(
            "Anaglyph",
            value,
            self.border_checkbox.isChecked(),
            self.border_spin.value(),
            self.outline_checkbox.isChecked(),
            self.outline_spin.value(),
            self.crop_checkbox.isChecked(),
        )
        self._set_label_image(self.anaglyph_label, anaglyph_image)


class ColorButton(QtWidgets.QPushButton):
    color_changed = QtCore.Signal(tuple)

    def __init__(self, initial: tuple[int, int, int], parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = initial
        self.clicked.connect(self._choose_color)
        self._refresh()

    @property
    def color(self) -> tuple[int, int, int]:
        return self._color

    def set_color(self, color: tuple[int, int, int]) -> None:
        self._color = color
        self._refresh()
        self.color_changed.emit(self._color)

    def _choose_color(self) -> None:
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self._color), self, "Select Material Color")
        if color.isValid():
            self.set_color((color.red(), color.green(), color.blue()))

    def _refresh(self) -> None:
        self.setText(f"RGB {self._color}")
        self.setStyleSheet(
            "QPushButton {"
            f"background-color: rgb({self._color[0]}, {self._color[1]}, {self._color[2]});"
            f"color: {'#111' if sum(self._color) > 420 else '#f3f3f3'};"
            "padding: 6px 10px;"
            "border-radius: 4px;"
            "}"
        )


class MainWindow(QtWidgets.QMainWindow):
    APP_VERSION = "0.9.0"
    PROJECT_SCHEMA_VERSION = 2
    DEFAULT_LIGHT_DATA = [
        {"enabled": True, "color": (255, 244, 214), "position": (8.0, 8.0, 10.0)},
        {"enabled": True, "color": (214, 235, 255), "position": (-8.0, 8.0, 10.0)},
        {"enabled": True, "color": (255, 214, 235), "position": (8.0, -8.0, 10.0)},
        {"enabled": True, "color": (214, 255, 227), "position": (-8.0, -8.0, 10.0)},
    ]
    MATERIAL_PRESETS = {
        "Default Wire": {
            "hollow": True,
            "wire_thickness": 0.10,
            "alpha": 90,
            "color": (54, 166, 255),
            "ambient": 0.55,
            "diffuse": 1.35,
        },
        "Gold": {
            "hollow": False,
            "wire_thickness": 0.10,
            "alpha": 100,
            "color": (212, 175, 55),
            "ambient": 0.40,
            "diffuse": 1.85,
        },
        "Glass Tube": {
            "hollow": True,
            "wire_thickness": 0.18,
            "alpha": 35,
            "color": (185, 235, 255),
            "ambient": 0.72,
            "diffuse": 1.10,
        },
        "Neon Cyan": {
            "hollow": True,
            "wire_thickness": 0.14,
            "alpha": 88,
            "color": (70, 255, 240),
            "ambient": 0.85,
            "diffuse": 1.55,
        },
        "Matte Solid": {
            "hollow": False,
            "wire_thickness": 0.10,
            "alpha": 100,
            "color": (205, 214, 224),
            "ambient": 0.60,
            "diffuse": 0.95,
        },
        "Dark Metal": {
            "hollow": False,
            "wire_thickness": 0.10,
            "alpha": 100,
            "color": (95, 105, 120),
            "ambient": 0.32,
            "diffuse": 1.45,
        },
    }
    STARTER_PROJECTS = (
        "Default Cube",
        "Golden Spiral",
        "Glass Bloom",
        "Symmetry Burst",
    )
    EXPORT_PRESETS = (
        "Custom",
        "Mono 1080p",
        "Square 1080",
        "Stereo Full SBS 1080p",
        "Stereo HSBS 1080p",
        "Anaglyph 1080p",
    )

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("IFS Animator")
        self.resize(1500, 920)
        self.setStatusBar(QtWidgets.QStatusBar(self))

        self._session_path = Path(__file__).resolve().with_name("ifs_autosave.json")
        self._history_dir = Path(__file__).resolve().with_name("history")
        self._recent_projects_path = Path(__file__).resolve().with_name("recent_projects.json")
        self._icon_path = Path(__file__).resolve().with_name("assets") / "app_icon.png"
        if self._icon_path.exists():
            self.setWindowIcon(QtGui.QIcon(str(self._icon_path)))
        self._restoring_camera = False
        self._camera_fov = 60.0
        self._suppress_preview_camera_sync = False
        self._light_editor_guard = False
        self._material_preset_guard = False
        self._keyframe_guard = False
        self._live_keyframe_sync_guard = False
        self._sequence_pattern = "frame_{frame:04d}.png"
        self._audio_path = ""
        self._recent_files: list[str] = []
        self._keyframes: list[dict] = []
        self._offscreen_preview = StereoPreviewWidget()
        self._stereo_adjust_vertices = np.zeros((0, 3), dtype=np.float32)
        self._stereo_adjust_faces = np.zeros((0, 3), dtype=np.int32)
        self._stereo_adjust_scene: dict | None = None
        self._base_segment_config = {
            "transform": {},
            "camera": {},
        }
        self._help_texts: dict[QtWidgets.QWidget, object] = {}
        self._tab_help_texts: dict[str, str] = {}
        self._light_data = self._default_light_data()

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._advance_frame)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        self.preview_panel = QtWidgets.QWidget()
        preview_layout = QtWidgets.QVBoxLayout(self.preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(8)

        header = QtWidgets.QHBoxLayout()
        preview_layout.addLayout(header)

        title = QtWidgets.QLabel("Preview")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        header.addWidget(title)
        header.addStretch()
        self.status_label = QtWidgets.QLabel("")
        header.addWidget(self.status_label)

        self.play_button = QtWidgets.QPushButton("Play")
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.fps_spin = QtWidgets.QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(24)
        self.frames_spin = QtWidgets.QSpinBox()
        self.frames_spin.setRange(1, 60000)
        self.frames_spin.setValue(90)
        self.frame_label = QtWidgets.QLabel("Current Frame: 0")
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 89)
        self.frame_slider.setMaximumWidth(520)

        self.preview_container = QtWidgets.QWidget()
        self.preview_container.setMinimumSize(120, 120)
        self.preview_container.setMaximumSize(16777215, 16777215)
        self.preview_container.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.preview = StereoPreviewWidget(self.preview_container)
        self.preview.setGeometry(0, 0, 960, 540)
        self.preview_image_label = QtWidgets.QLabel(self.preview_container)
        self.preview_image_label.setGeometry(0, 0, 960, 540)
        self.preview_image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.preview_image_label.setStyleSheet("QLabel { background: #111317; border: 1px solid #20262d; }")
        self.preview_image_label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.preview_image_label.raise_()
        preview_layout.addWidget(self.preview_container, 1)

        playback_row = QtWidgets.QHBoxLayout()
        playback_row.addStretch()
        playback_row.addWidget(self.play_button)
        playback_row.addWidget(self.stop_button)
        playback_row.addSpacing(10)
        playback_row.addWidget(QtWidgets.QLabel("FPS"))
        playback_row.addWidget(self.fps_spin)
        playback_row.addWidget(QtWidgets.QLabel("Frames"))
        playback_row.addWidget(self.frames_spin)
        playback_row.addSpacing(10)
        playback_row.addWidget(self.frame_label)
        playback_row.addStretch()
        preview_layout.addLayout(playback_row)

        slider_row = QtWidgets.QHBoxLayout()
        slider_row.addStretch()
        slider_row.addWidget(self.frame_slider)
        slider_row.addStretch()
        preview_layout.addLayout(slider_row)

        controls_panel = QtWidgets.QWidget()
        controls_layout = QtWidgets.QVBoxLayout(controls_panel)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(8)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        controls_layout.addWidget(self.tabs, 1)

        self.help_label = QtWidgets.QLabel("Select a control to see its effect on the animation.")
        self.help_label.setWordWrap(True)
        self.help_label.setMinimumHeight(44)
        self.help_label.setStyleSheet("QLabel { color: #cfd6dd; padding: 6px 8px; background: #14181c; border: 1px solid #2a3138; }")
        self.help_label.hide()
        controls_layout.addWidget(self.help_label, 0)

        self.controls_scroll = QtWidgets.QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.controls_scroll.setWidget(controls_panel)
        self.controls_scroll.setMinimumHeight(300)
        self.controls_scroll.setMaximumHeight(300)

        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.main_splitter.addWidget(self.preview_panel)
        self.main_splitter.addWidget(self.controls_scroll)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)
        self.main_splitter.setSizes([552, 368])
        root.addWidget(self.main_splitter, 1)

        self._build_shape_tab()
        self._build_material_tab()
        self._build_lights_tab()
        self._build_animation_tab()
        self._build_camera_tab()
        self._build_view_tab()

        self._wire_updates()
        self._setup_help_texts()
        self._recent_files = self._load_recent_files()
        self._refresh_runtime_info()
        self._refresh_recent_files_ui()
        self._load_autosave_or_defaults()
        self._apply_main_splitter_layout()
        self._sync_preview_widget_geometry()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if not hasattr(self, "frame_slider") or not hasattr(self, "preview_width"):
            return
        self._apply_main_splitter_layout()
        self._sync_preview_widget_geometry()
        self._update_preview_snapshot(self._scene_config_for_frame())

    def _apply_main_splitter_layout(self) -> None:
        if not hasattr(self, "main_splitter"):
            return
        total_height = max(1, self.main_splitter.height())
        bottom_target = min(300, max(120, total_height - 120))
        top_target = max(120, total_height - bottom_target)
        self.main_splitter.setSizes([top_target, bottom_target])

    def _sync_preview_widget_geometry(self) -> None:
        if not hasattr(self, "preview_container") or not hasattr(self, "preview_panel"):
            return
        target_size = QtCore.QSize(960, 540)
        if hasattr(self, "preview_width") and hasattr(self, "preview_height") and hasattr(self, "view_mode"):
            mode = self._scene_config_for_frame().get("view", {}).get("mode", self.view_mode.currentText())
            target_size = self.preview.actual_size_for_mode(
                QtCore.QSize(self.preview_width.value(), self.preview_height.value()),
                mode,
            )
        available_width = max(120, self.preview_panel.width() - 32)
        available_height = max(120, self.main_splitter.sizes()[0] - 72) if hasattr(self, "main_splitter") else max(120, self.preview_panel.height() - 72)
        scale = min(
            available_width / max(1, target_size.width()),
            available_height / max(1, target_size.height()),
        )
        width = max(120, int(target_size.width() * scale))
        height = max(120, int(target_size.height() * scale))
        x = max(0, (self.preview_container.width() - width) // 2)
        y = max(0, (self.preview_container.height() - height) // 2)
        rect = QtCore.QRect(x, y, width, height)
        self.preview.setGeometry(rect)
        self.preview_image_label.setGeometry(rect)

    def _sync_segment_preview_geometry(self, target_size: QtCore.QSize | None = None) -> None:
        return

    def _build_shape_tab(self) -> None:
        tab = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(tab)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(10)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        outer.addLayout(grid)

        shape_box = QtWidgets.QGroupBox("Shape")
        shape_form = QtWidgets.QFormLayout(shape_box)
        self.shape_combo = QtWidgets.QComboBox()
        self.shape_combo.addItems(
            [
                "Cube",
                "Cylinder",
                "Sphere",
                "Torus",
                "Tetrahedron",
            ]
        )
        self.fold_mode_combo = QtWidgets.QComboBox()
        self.fold_mode_combo.addItems(["None", "Mirror", "PolyFold", "Symmetry"])
        self.fold_count_spin = QtWidgets.QSpinBox()
        self.fold_count_spin.setRange(2, 16)
        self.fold_count_spin.setValue(4)
        self.size_x = self._double_spin(2.0, 0.1, 20.0, 0.1)
        self.size_y = self._double_spin(2.0, 0.1, 20.0, 0.1)
        self.size_z = self._double_spin(2.0, 0.1, 20.0, 0.1)
        self.vertices_spin = QtWidgets.QSpinBox()
        self.vertices_spin.setRange(12, 5000)
        self.vertices_spin.setValue(96)
        self.faces_spin = QtWidgets.QSpinBox()
        self.faces_spin.setRange(12, 10000)
        self.faces_spin.setValue(144)
        shape_form.addRow("Shape", self.shape_combo)
        shape_form.addRow("Size X", self.size_x)
        shape_form.addRow("Size Y", self.size_y)
        shape_form.addRow("Size Z", self.size_z)
        shape_form.addRow("Vertices", self.vertices_spin)
        shape_form.addRow("Faces", self.faces_spin)
        shape_form.addRow("Fold / Symmetry", self.fold_mode_combo)
        shape_form.addRow("Fold Count", self.fold_count_spin)
        grid.addWidget(shape_box, 0, 0)

        material_box = QtWidgets.QGroupBox("Material")
        material_form = QtWidgets.QFormLayout(material_box)
        self.material_preset_combo = QtWidgets.QComboBox()
        self.material_preset_combo.addItems(["Custom", "Default Wire", "Gold", "Glass Tube", "Neon Cyan", "Matte Solid", "Dark Metal"])
        self.hollow_checkbox = QtWidgets.QCheckBox("Use Hollow / Wireframe")
        self.wire_thickness = self._double_spin(0.08, 0.01, 2.0, 0.01)
        self.alpha_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(5, 100)
        self.alpha_slider.setValue(90)
        self.alpha_value = QtWidgets.QLabel("0.90")
        alpha_widget = QtWidgets.QWidget()
        alpha_layout = QtWidgets.QHBoxLayout(alpha_widget)
        alpha_layout.setContentsMargins(0, 0, 0, 0)
        alpha_layout.addWidget(self.alpha_slider)
        alpha_layout.addWidget(self.alpha_value)
        self.color_button = ColorButton((54, 166, 255))
        self.gradient_enabled_checkbox = QtWidgets.QCheckBox("Use Iteration Gradient")
        self.gradient_left_button = ColorButton((54, 166, 255))
        self.gradient_mid_button = ColorButton((255, 191, 0))
        self.gradient_right_button = ColorButton((255, 92, 138))
        self.gradient_speed = self._double_spin(1.0, 0.25, 4.0, 0.05)
        self.ambient_spin = self._double_spin(0.55, 0.0, 2.0, 0.05)
        self.diffuse_spin = self._double_spin(1.35, 0.0, 3.0, 0.05)
        material_form.addRow("Preset", self.material_preset_combo)
        material_form.addRow("Mode", self.hollow_checkbox)
        material_form.addRow("Wire Thickness", self.wire_thickness)
        material_form.addRow("Transparency", alpha_widget)
        material_form.addRow("Material Color", self.color_button)
        material_form.addRow("Ambient", self.ambient_spin)
        material_form.addRow("Diffuse", self.diffuse_spin)
        grid.addWidget(material_box, 0, 1)

        gradient_box = QtWidgets.QGroupBox("Gradient")
        gradient_form = QtWidgets.QFormLayout(gradient_box)
        gradient_form.addRow("Enabled", self.gradient_enabled_checkbox)
        gradient_form.addRow("Left Color", self.gradient_left_button)
        gradient_form.addRow("Middle Color", self.gradient_mid_button)
        gradient_form.addRow("Right Color", self.gradient_right_button)
        gradient_form.addRow("Color Speed", self.gradient_speed)
        grid.addWidget(gradient_box, 0, 2)

        light_box = QtWidgets.QGroupBox("Lights")
        light_form = QtWidgets.QFormLayout(light_box)
        self.light_combo = QtWidgets.QComboBox()
        self.light_combo.addItems(["Light 1", "Light 2", "Light 3", "Light 4"])
        self.light_enabled_checkbox = QtWidgets.QCheckBox("Light On")
        self.light_color_button = ColorButton((255, 244, 214))
        self.light_x = self._double_spin(8.0, -50.0, 50.0, 0.1)
        self.light_y = self._double_spin(8.0, -50.0, 50.0, 0.1)
        self.light_z = self._double_spin(10.0, -50.0, 50.0, 0.1)
        light_note = QtWidgets.QLabel("Edit global light positions and colors here.")
        light_note.setWordWrap(True)
        light_form.addRow("Selected Light", self.light_combo)
        light_form.addRow("Enabled", self.light_enabled_checkbox)
        light_form.addRow("Color", self.light_color_button)
        light_form.addRow("Position X", self.light_x)
        light_form.addRow("Position Y", self.light_y)
        light_form.addRow("Position Z", self.light_z)
        light_form.addRow(light_note)
        grid.addWidget(light_box, 0, 3)

        camera_box = QtWidgets.QGroupBox("Base Camera")
        camera_form = QtWidgets.QFormLayout(camera_box)
        self.base_camera_x = self._double_spin(0.0, -50.0, 50.0, 0.1)
        self.base_camera_y = self._double_spin(0.0, -50.0, 50.0, 0.1)
        self.base_camera_z = self._double_spin(0.0, -50.0, 50.0, 0.1)
        self.base_camera_distance = self._double_spin(12.0, 1.0, 200.0, 0.5)
        self.base_camera_elevation = self._double_spin(20.0, -89.0, 89.0, 1.0)
        self.base_camera_azimuth = self._double_spin(35.0, -360.0, 360.0, 1.0)
        camera_form.addRow("Target X", self.base_camera_x)
        camera_form.addRow("Target Y", self.base_camera_y)
        camera_form.addRow("Target Z", self.base_camera_z)
        camera_form.addRow("Zoom", self.base_camera_distance)
        camera_form.addRow("Pitch", self.base_camera_elevation)
        camera_form.addRow("Yaw", self.base_camera_azimuth)
        grid.addWidget(camera_box, 0, 4)

        for col in range(5):
            grid.setColumnStretch(col, 1)
        outer.addStretch()
        self.tabs.addTab(tab, "Scene Properties")

    def _build_transform_tab(self) -> None:
        return

    def _build_material_tab(self) -> None:
        return

    def _build_lights_tab(self) -> None:
        return

    def _build_animation_tab(self) -> None:
        tab = QtWidgets.QWidget()
        outer_layout = QtWidgets.QVBoxLayout(tab)
        outer_layout.setContentsMargins(6, 6, 6, 6)
        outer_layout.setSpacing(10)

        top_bar = QtWidgets.QHBoxLayout()
        self.quick_add_button = QtWidgets.QPushButton("Add")
        self.quick_save_button = QtWidgets.QPushButton("Save")
        top_bar.addWidget(self.quick_add_button)
        top_bar.addWidget(self.quick_save_button)
        top_bar.addStretch()
        outer_layout.addLayout(top_bar)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(12)
        outer_layout.addLayout(body, 1)

        keyframe_panel = QtWidgets.QWidget()
        keyframe_layout = QtWidgets.QVBoxLayout(keyframe_panel)
        keyframe_layout.setContentsMargins(0, 0, 0, 0)
        keyframe_layout.setSpacing(8)
        self.keyframe_frame_spin = QtWidgets.QDoubleSpinBox()
        self.keyframe_frame_spin.setRange(0.1, 600.0)
        self.keyframe_frame_spin.setDecimals(2)
        self.keyframe_frame_spin.setSingleStep(0.1)
        self.keyframe_frame_spin.setValue(1.0)
        self.keyframe_use_current_button = QtWidgets.QPushButton("Use Remaining Time")
        self.keyframe_easing_combo = QtWidgets.QComboBox()
        self.keyframe_easing_combo.addItems(["Linear", "Ease In", "Ease Out", "Ease In Out", "Hold"])

        table_row = QtWidgets.QHBoxLayout()
        self.keyframe_table = QtWidgets.QTableWidget(0, 4)
        self.keyframe_table.setHorizontalHeaderLabels(["Start", "End", "Seconds", "Easing"])
        self.keyframe_table.verticalHeader().setVisible(False)
        self.keyframe_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.keyframe_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.keyframe_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.keyframe_table.horizontalHeader().setStretchLastSection(True)
        self.keyframe_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.keyframe_table.setMinimumWidth(220)
        self.keyframe_table.setMaximumWidth(320)
        self.keyframe_table.setMinimumHeight(180)
        self.keyframe_table.setMaximumHeight(220)
        self.keyframe_table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.keyframe_table.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        table_row.addWidget(self.keyframe_table, 1)

        button_bar = QtWidgets.QVBoxLayout()
        self.keyframe_add_button = QtWidgets.QPushButton("+")
        self.keyframe_insert_button = QtWidgets.QPushButton(">")
        self.keyframe_duplicate_button = QtWidgets.QPushButton("⧉")
        self.keyframe_move_button = QtWidgets.QPushButton("↑")
        self.keyframe_move_down_button = QtWidgets.QPushButton("↓")
        self.keyframe_update_button = QtWidgets.QPushButton("✓")
        self.keyframe_remove_button = QtWidgets.QPushButton("-")
        for button in (
            self.keyframe_add_button,
            self.keyframe_insert_button,
            self.keyframe_duplicate_button,
            self.keyframe_move_button,
            self.keyframe_move_down_button,
            self.keyframe_update_button,
            self.keyframe_remove_button,
        ):
            button.setFixedSize(32, 28)
            button_bar.addWidget(button)
        button_bar.addStretch()
        table_row.addSpacing(4)
        table_row.addLayout(button_bar)
        keyframe_layout.addLayout(table_row, 0)
        keyframe_layout.addStretch(1)
        body.addWidget(keyframe_panel, 2)

        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QGridLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setHorizontalSpacing(12)
        right_layout.setVerticalSpacing(10)

        transform_box = QtWidgets.QGroupBox("Transform")
        transform_grid = QtWidgets.QGridLayout(transform_box)
        transform_box.setMaximumWidth(400)
        left_form = QtWidgets.QFormLayout()
        right_form = QtWidgets.QFormLayout()
        self.scale_x = self._double_spin(1.0, 0.1, 3.0, 0.01)
        self.scale_y = self._double_spin(1.0, 0.1, 3.0, 0.01)
        self.scale_z = self._double_spin(1.0, 0.1, 3.0, 0.01)
        self.rotate_x = self._double_spin(22.5, -360.0, 360.0, 1.0)
        self.rotate_y = self._double_spin(17.5, -360.0, 360.0, 1.0)
        self.rotate_z = self._double_spin(0.0, -360.0, 360.0, 1.0)
        self.add_x = self._double_spin(0.0, -20.0, 20.0, 0.1)
        self.add_y = self._double_spin(0.0, -20.0, 20.0, 0.1)
        self.add_z = self._double_spin(0.0, -20.0, 20.0, 0.1)
        self.iterations_spin = QtWidgets.QSpinBox()
        self.iterations_spin.setRange(-60, 60)
        self.iterations_spin.setValue(0)
        for label, widget in (("Scale X", self.scale_x), ("Scale Y", self.scale_y), ("Scale Z", self.scale_z), ("Rotate X", self.rotate_x), ("Rotate Y", self.rotate_y), ("Rotate Z", self.rotate_z)):
            left_form.addRow(label, widget)
        for label, widget in (("Add X", self.add_x), ("Add Y", self.add_y), ("Add Z", self.add_z), ("Iterations", self.iterations_spin)):
            right_form.addRow(label, widget)
        transform_grid.addLayout(left_form, 0, 0)
        transform_grid.addLayout(right_form, 0, 1)
        transform_grid.setColumnStretch(0, 1)
        transform_grid.setColumnStretch(1, 1)
        right_layout.addWidget(transform_box, 1, 0)

        camera_box = QtWidgets.QGroupBox("Camera Movement")
        camera_form = QtWidgets.QFormLayout(camera_box)
        camera_box.setMaximumWidth(280)
        self.camera_x = self._double_spin(0.0, -50.0, 50.0, 0.1)
        self.camera_y = self._double_spin(0.0, -50.0, 50.0, 0.1)
        self.camera_z = self._double_spin(0.0, -50.0, 50.0, 0.1)
        self.camera_distance = self._double_spin(12.0, 1.0, 200.0, 0.5)
        self.camera_elevation = self._double_spin(20.0, -89.0, 89.0, 1.0)
        self.camera_azimuth = self._double_spin(35.0, -360.0, 360.0, 1.0)
        self.camera_note = QtWidgets.QLabel("")
        self.camera_zoom_label = QtWidgets.QLabel("Zoom")
        self.camera_pitch_label = QtWidgets.QLabel("Pitch")
        self.camera_yaw_label = QtWidgets.QLabel("Yaw")
        self.camera_zoom_delta = self._double_spin(0.0, -200.0, 200.0, 0.5)
        self.camera_pitch_delta = self._double_spin(0.0, -360.0, 360.0, 1.0)
        self.camera_yaw_turns = self._double_spin(0.0, -10.0, 10.0, 0.1)
        self.reset_camera_button = QtWidgets.QPushButton("Reset Camera")
        camera_form.addRow(self.camera_zoom_label, self.camera_zoom_delta)
        camera_form.addRow(self.camera_pitch_label, self.camera_pitch_delta)
        camera_form.addRow(self.camera_yaw_label, self.camera_yaw_turns)
        camera_form.addRow("Camera Reset", self.reset_camera_button)
        right_layout.addWidget(camera_box, 1, 1)

        timing_box = QtWidgets.QGroupBox("Segment")
        timing_form = QtWidgets.QFormLayout(timing_box)
        timing_box.setMaximumWidth(220)
        timing_form.addRow("Seconds", self.keyframe_frame_spin)
        timing_form.addRow("Remaining", self.keyframe_use_current_button)
        timing_form.addRow("Easing", self.keyframe_easing_combo)
        right_layout.addWidget(timing_box, 1, 2)

        preview_panel = QtWidgets.QWidget()
        preview_panel_layout = QtWidgets.QVBoxLayout(preview_panel)
        preview_panel_layout.setContentsMargins(0, 0, 0, 0)
        preview_panel_layout.setSpacing(8)
        preview_box = QtWidgets.QGroupBox("Segment Preview")
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        self.keyframe_start_preview = QtWidgets.QLabel("Segment Start")
        self.keyframe_end_preview = QtWidgets.QLabel("Segment End")
        for label in (self.keyframe_start_preview, self.keyframe_end_preview):
            label.setMinimumSize(280, 0)
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("QLabel { background: #121417; color: #cdd3db; border: 1px solid #2d333b; }")
            preview_layout.addWidget(label, 1)
        preview_panel_layout.addWidget(preview_box, 1)
        right_layout.addWidget(preview_panel, 0, 3, 2, 1)
        right_layout.setColumnStretch(0, 3)
        right_layout.setColumnStretch(1, 2)
        right_layout.setColumnStretch(2, 2)
        right_layout.setColumnStretch(3, 3)
        right_layout.setRowStretch(0, 0)
        right_layout.setRowStretch(1, 1)
        body.addWidget(right_panel, 6)

        self.tabs.addTab(tab, "Animator")


    def _build_keyframes_tab(self) -> None:
        return

    def _build_camera_tab(self) -> None:
        return

    def _build_view_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(12)
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        layout.addLayout(grid)

        stereo_box = QtWidgets.QGroupBox("Stereo")
        stereo_form = QtWidgets.QFormLayout(stereo_box)
        self.view_mode = QtWidgets.QComboBox()
        self.view_mode.addItems(["Mono", "Cross View", "Parallel View", "Anaglyph"])
        self.eye_separation = self._double_spin(0.5, 0.01, 3.0, 0.01)
        self.stereo_window_spin = QtWidgets.QDoubleSpinBox()
        self.stereo_window_spin.setRange(-20.0, 20.0)
        self.stereo_window_spin.setDecimals(1)
        self.stereo_window_spin.setSingleStep(0.1)
        self.stereo_window_spin.setValue(0.0)
        self.stereo_adjust_button = QtWidgets.QPushButton("Adjust...")
        stereo_window_widget = QtWidgets.QWidget()
        stereo_window_layout = QtWidgets.QHBoxLayout(stereo_window_widget)
        stereo_window_layout.setContentsMargins(0, 0, 0, 0)
        stereo_window_layout.addWidget(self.stereo_window_spin, 1)
        stereo_window_layout.addWidget(self.stereo_adjust_button)
        self.stereo_border_checkbox = QtWidgets.QCheckBox("White Border")
        self.stereo_border_thickness_spin = QtWidgets.QDoubleSpinBox()
        self.stereo_border_thickness_spin.setRange(0.1, 10.0)
        self.stereo_border_thickness_spin.setDecimals(2)
        self.stereo_border_thickness_spin.setSingleStep(0.1)
        self.stereo_border_thickness_spin.setValue(1.0)
        self.stereo_outline_checkbox = QtWidgets.QCheckBox("Black Outline")
        self.stereo_outline_thickness_spin = QtWidgets.QDoubleSpinBox()
        self.stereo_outline_thickness_spin.setRange(0.1, 10.0)
        self.stereo_outline_thickness_spin.setDecimals(2)
        self.stereo_outline_thickness_spin.setSingleStep(0.1)
        self.stereo_outline_thickness_spin.setValue(0.5)
        self.stereo_crop_checkbox = QtWidgets.QCheckBox("Crop Stereo Window")
        self.stereo_crop_checkbox.setChecked(True)
        self.show_floor_checkbox = QtWidgets.QCheckBox("Show Floor / Grid")
        self.show_floor_checkbox.setChecked(True)
        stereo_form.addRow("View Mode", self.view_mode)
        stereo_form.addRow("Eye Separation", self.eye_separation)
        stereo_form.addRow("Stereo Window", stereo_window_widget)
        stereo_form.addRow("Window Border", self.stereo_border_checkbox)
        stereo_form.addRow("Border %", self.stereo_border_thickness_spin)
        stereo_form.addRow("Black Outline", self.stereo_outline_checkbox)
        stereo_form.addRow("Outline %", self.stereo_outline_thickness_spin)
        stereo_form.addRow("Crop Window", self.stereo_crop_checkbox)
        stereo_form.addRow("Floor", self.show_floor_checkbox)
        grid.addWidget(stereo_box, 0, 0)

        preview_box = QtWidgets.QGroupBox("Preview")
        preview_form = QtWidgets.QFormLayout(preview_box)
        self.preview_quality = QtWidgets.QSpinBox()
        self.preview_quality.setRange(5, 100)
        self.preview_quality.setValue(35)
        self.background_color_button = ColorButton((17, 19, 23))
        self.preview_width = QtWidgets.QSpinBox()
        self.preview_width.setRange(96, 3840)
        self.preview_width.setValue(480)
        self.preview_height = QtWidgets.QSpinBox()
        self.preview_height.setRange(54, 2160)
        self.preview_height.setValue(270)
        preview_form.addRow("Quality %", self.preview_quality)
        preview_form.addRow("Background", self.background_color_button)
        preview_form.addRow("Width/Eye", self.preview_width)
        preview_form.addRow("Height/Eye", self.preview_height)
        grid.addWidget(preview_box, 0, 1)

        render_box = QtWidgets.QGroupBox("Render")
        render_form = QtWidgets.QFormLayout(render_box)
        self.render_quality = QtWidgets.QSpinBox()
        self.render_quality.setRange(5, 300)
        self.render_quality.setValue(100)
        self.render_width = QtWidgets.QSpinBox()
        self.render_width.setRange(160, 7680)
        self.render_width.setValue(1920)
        self.render_height = QtWidgets.QSpinBox()
        self.render_height.setRange(90, 4320)
        self.render_height.setValue(1080)
        self.export_preset_combo = QtWidgets.QComboBox()
        self.export_preset_combo.addItems(self.EXPORT_PRESETS)
        self.apply_export_preset_button = QtWidgets.QPushButton("Apply")
        export_preset_widget = QtWidgets.QWidget()
        export_preset_layout = QtWidgets.QHBoxLayout(export_preset_widget)
        export_preset_layout.setContentsMargins(0, 0, 0, 0)
        export_preset_layout.addWidget(self.export_preset_combo, 1)
        export_preset_layout.addWidget(self.apply_export_preset_button)
        self.transparent_export_checkbox = QtWidgets.QCheckBox("Transparent PNG / Sequence")
        self.render_button = QtWidgets.QPushButton("Render PNG")
        self.render_video_button = QtWidgets.QPushButton("Render MP4")
        self.render_sequence_button = QtWidgets.QPushButton("Render Sequence")
        render_form.addRow("Quality %", self.render_quality)
        render_form.addRow("Export Preset", export_preset_widget)
        render_form.addRow("Width/Eye", self.render_width)
        render_form.addRow("Height/Eye", self.render_height)
        render_form.addRow("Alpha Export", self.transparent_export_checkbox)
        render_form.addRow("Still Output", self.render_button)
        render_form.addRow("Animation Output", self.render_video_button)
        render_form.addRow("Frame Output", self.render_sequence_button)
        audio_widget = QtWidgets.QWidget()
        audio_layout = QtWidgets.QHBoxLayout(audio_widget)
        audio_layout.setContentsMargins(0, 0, 0, 0)
        self.audio_file_edit = QtWidgets.QLineEdit()
        self.audio_file_edit.setPlaceholderText("Optional audio file for MP4 render")
        self.audio_browse_button = QtWidgets.QPushButton("Browse")
        audio_layout.addWidget(self.audio_file_edit, 1)
        audio_layout.addWidget(self.audio_browse_button)
        render_form.addRow("Audio / BGM", audio_widget)
        grid.addWidget(render_box, 0, 2)

        project_box = QtWidgets.QGroupBox("Project")
        project_form = QtWidgets.QFormLayout(project_box)
        self.save_config_button = QtWidgets.QPushButton("Save Config")
        self.load_config_button = QtWidgets.QPushButton("Load Config")
        self.reset_project_button = QtWidgets.QPushButton("Reset Project")
        self.recent_files_combo = QtWidgets.QComboBox()
        self.recent_files_combo.setMinimumContentsLength(18)
        self.open_recent_button = QtWidgets.QPushButton("Open Recent")
        recent_widget = QtWidgets.QWidget()
        recent_layout = QtWidgets.QHBoxLayout(recent_widget)
        recent_layout.setContentsMargins(0, 0, 0, 0)
        recent_layout.addWidget(self.recent_files_combo, 1)
        recent_layout.addWidget(self.open_recent_button)
        self.starter_project_combo = QtWidgets.QComboBox()
        self.starter_project_combo.addItems(self.STARTER_PROJECTS)
        self.load_starter_button = QtWidgets.QPushButton("Load Starter")
        starter_widget = QtWidgets.QWidget()
        starter_layout = QtWidgets.QHBoxLayout(starter_widget)
        starter_layout.setContentsMargins(0, 0, 0, 0)
        starter_layout.addWidget(self.starter_project_combo, 1)
        starter_layout.addWidget(self.load_starter_button)
        self.runtime_info_label = QtWidgets.QLabel("")
        self.runtime_info_label.setWordWrap(True)
        self.about_button = QtWidgets.QPushButton("About")
        project_form.addRow("Config Save", self.save_config_button)
        project_form.addRow("Config Load", self.load_config_button)
        project_form.addRow("Recent Files", recent_widget)
        project_form.addRow("Starter Scene", starter_widget)
        project_form.addRow("Runtime", self.runtime_info_label)
        project_form.addRow("About", self.about_button)
        project_form.addRow("Fresh Start", self.reset_project_button)
        grid.addWidget(project_box, 0, 3)

        for col in range(4):
            grid.setColumnStretch(col, 1)
        layout.addStretch()
        self.tabs.addTab(tab, "View / Render")


    def _selected_light_index(self) -> int:
        return self.light_combo.currentIndex()

    def _selected_table_row(self) -> int | None:
        row = self.keyframe_table.currentRow()
        if row < 0:
            return None
        return row

    def _base_row_selected(self) -> bool:
        return self._selected_table_row() == 0

    def _default_light_data(self) -> list[dict]:
        return [
            {
                "enabled": bool(light["enabled"]),
                "color": tuple(light["color"]),
                "position": tuple(float(value) for value in light["position"]),
            }
            for light in self.DEFAULT_LIGHT_DATA
        ]

    def _default_project_config(self) -> dict:
        default_base_transform = {
            "scale_x": 0.9,
            "scale_y": 0.9,
            "scale_z": 0.9,
            "rotate_x": 0.0,
            "rotate_y": 0.0,
            "rotate_z": 1.0,
            "add_x": 0.0,
            "add_y": 0.0,
            "add_z": 0.0,
            "iterations": 12,
        }
        default_keyframe = {
            "duration": 1.0,
            "easing": "Linear",
            "config": {
                "transform": {
                    "scale_x": 1.0,
                    "scale_y": 1.0,
                    "scale_z": 1.0,
                    "rotate_x": 0.0,
                    "rotate_y": 0.0,
                    "rotate_z": 0.0,
                    "add_x": 0.0,
                    "add_y": 0.0,
                    "add_z": 0.0,
                    "iterations": 0,
                },
                "camera": {
                    "center_x": 0.0,
                    "center_y": 0.0,
                    "center_z": 0.0,
                    "distance": 12.0,
                    "elevation": 20.0,
                    "azimuth": 35.0,
                    "fov": 60.0,
                },
                "camera_motion": {
                    "zoom_delta": 0.0,
                    "pitch_delta": 0.0,
                    "yaw_turns": 0.0,
                },
            },
        }
        return {
            "project": {
                "app": "IFS Animator",
                "schema_version": self.PROJECT_SCHEMA_VERSION,
            },
            "shape": {
                "type": "Cube",
                "fold_mode": "None",
                "fold_count": 4,
                "size_x": 2.0,
                "size_y": 2.0,
                "size_z": 2.0,
                "vertices": 96,
                "faces": 144,
            },
            "material": {
                "hollow": True,
                "wire_thickness": 0.1,
                "alpha": 90,
                "color": [54, 166, 255],
                "gradient_enabled": False,
                "gradient_left": [54, 166, 255],
                "gradient_mid": [255, 191, 0],
                "gradient_right": [255, 92, 138],
                "gradient_speed": 1.0,
                "ambient": 0.55,
                "diffuse": 1.35,
                "lights": [
                    {
                        "enabled": bool(light["enabled"]),
                        "color": list(light["color"]),
                        "position": [float(value) for value in light["position"]],
                    }
                    for light in self._default_light_data()
                ],
            },
            "transform": dict(default_base_transform),
            "animation": {
                "frames": 24,
                "current_frame": 0,
                "fps": 24,
            },
            "camera": {
                "center_x": 0.0,
                "center_y": 0.0,
                "center_z": 0.0,
                "distance": 12.0,
                "elevation": 20.0,
                "azimuth": 35.0,
                "fov": 60.0,
            },
            "view": {
                "mode": "Mono",
                "eye_separation": 0.5,
                "stereo_window": 0.0,
                "stereo_border_enabled": False,
                "stereo_border_thickness": 1.0,
                "stereo_outline_enabled": False,
                "stereo_outline_thickness": 0.5,
                "stereo_crop_enabled": True,
                "background_color": [17, 19, 23],
                "preview_quality": 35,
                "render_quality": 100,
                "export_preset": "Custom",
                "preview_width": 480,
                "preview_height": 270,
                "render_width": 1920,
                "render_height": 1080,
                "transparent_export": False,
                "show_floor": True,
                "sequence_pattern": "frame_{frame:04d}.png",
            },
            "keyframes": {"items": [default_keyframe]},
        }

    def _starter_project_config(self, name: str) -> dict:
        config = self._default_project_config()
        material = config["material"]
        shape = config["shape"]
        view = config["view"]
        keyframe = config["keyframes"]["items"][0]
        transform = keyframe["config"]["transform"]
        camera_motion = keyframe["config"]["camera_motion"]

        if name == "Golden Spiral":
            material.update(
                {
                    "preset": "Gold",
                    "hollow": False,
                    "alpha": 100,
                    "color": [212, 175, 55],
                    "ambient": 0.4,
                    "diffuse": 1.85,
                }
            )
            shape["fold_mode"] = "PolyFold"
            shape["fold_count"] = 5
            transform.update({"scale_x": 0.92, "scale_y": 0.92, "scale_z": 0.92, "rotate_z": 18.0, "iterations": 18})
            camera_motion.update({"zoom_delta": -2.0, "yaw_turns": 0.5})
            keyframe["duration"] = 4.0
        elif name == "Glass Bloom":
            material.update(
                {
                    "preset": "Glass Tube",
                    "hollow": True,
                    "wire_thickness": 0.18,
                    "alpha": 35,
                    "color": [185, 235, 255],
                    "ambient": 0.72,
                    "diffuse": 1.1,
                    "gradient_enabled": True,
                    "gradient_left": [185, 235, 255],
                    "gradient_mid": [255, 160, 220],
                    "gradient_right": [120, 255, 210],
                    "gradient_speed": 1.25,
                }
            )
            shape["fold_mode"] = "Symmetry"
            shape["fold_count"] = 6
            transform.update({"scale_x": 0.88, "scale_y": 0.88, "scale_z": 0.88, "rotate_x": 12.0, "rotate_z": 14.0, "iterations": 16})
            camera_motion.update({"pitch_delta": 18.0, "yaw_turns": 0.35})
            keyframe["duration"] = 3.5
        elif name == "Symmetry Burst":
            material.update(
                {
                    "preset": "Neon Cyan",
                    "hollow": True,
                    "wire_thickness": 0.14,
                    "alpha": 88,
                    "color": [70, 255, 240],
                    "ambient": 0.85,
                    "diffuse": 1.55,
                    "gradient_enabled": True,
                    "gradient_left": [70, 255, 240],
                    "gradient_mid": [255, 214, 64],
                    "gradient_right": [255, 96, 150],
                    "gradient_speed": 1.5,
                }
            )
            shape["fold_mode"] = "Symmetry"
            shape["fold_count"] = 8
            transform.update({"scale_x": 0.9, "scale_y": 0.9, "scale_z": 0.9, "rotate_x": 8.0, "rotate_y": 12.0, "rotate_z": 20.0, "iterations": 22})
            camera_motion.update({"zoom_delta": -1.5, "pitch_delta": 10.0, "yaw_turns": 0.75})
            keyframe["duration"] = 5.0
            view["mode"] = "Mono"
        return config

    def _apply_export_preset(self) -> None:
        preset = self.export_preset_combo.currentText()
        if preset == "Mono 1080p":
            self.view_mode.setCurrentText("Mono")
            self.render_width.setValue(1920)
            self.render_height.setValue(1080)
        elif preset == "Square 1080":
            self.view_mode.setCurrentText("Mono")
            self.render_width.setValue(1080)
            self.render_height.setValue(1080)
        elif preset == "Stereo Full SBS 1080p":
            self.view_mode.setCurrentText("Parallel View")
            self.render_width.setValue(1920)
            self.render_height.setValue(1080)
        elif preset == "Stereo HSBS 1080p":
            self.view_mode.setCurrentText("Parallel View")
            self.render_width.setValue(960)
            self.render_height.setValue(1080)
        elif preset == "Anaglyph 1080p":
            self.view_mode.setCurrentText("Anaglyph")
            self.render_width.setValue(1920)
            self.render_height.setValue(1080)
        self._apply_preview_size()
        self.statusBar().showMessage(f"Export preset applied: {preset}", 4000)

    def _mark_export_preset_custom(self) -> None:
        if not hasattr(self, "export_preset_combo"):
            return
        if self.export_preset_combo.currentText() != "Custom":
            self.export_preset_combo.blockSignals(True)
            self.export_preset_combo.setCurrentText("Custom")
            self.export_preset_combo.blockSignals(False)

    def _stereo_adjustable_mode(self) -> bool:
        return self.view_mode.currentText() in {"Cross View", "Parallel View", "Anaglyph"}

    def _update_stereo_window_ui(self) -> None:
        enabled = self._stereo_adjustable_mode()
        self.stereo_window_spin.setEnabled(enabled)
        self.stereo_adjust_button.setEnabled(enabled)
        self.stereo_border_checkbox.setEnabled(enabled)
        self.stereo_border_thickness_spin.setEnabled(enabled and self.stereo_border_checkbox.isChecked())
        self.stereo_outline_checkbox.setEnabled(enabled)
        self.stereo_outline_thickness_spin.setEnabled(enabled and self.stereo_outline_checkbox.isChecked())
        self.stereo_crop_checkbox.setEnabled(enabled)

    def _load_recent_files(self) -> list[str]:
        try:
            with open(self._recent_projects_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return []
        files = payload.get("files", []) if isinstance(payload, dict) else []
        if not isinstance(files, list):
            return []
        cleaned: list[str] = []
        for path in files:
            if not isinstance(path, str):
                continue
            if Path(path).exists() and path not in cleaned:
                cleaned.append(path)
        return cleaned[:10]

    def _save_recent_files(self) -> None:
        try:
            with open(self._recent_projects_path, "w", encoding="utf-8") as handle:
                json.dump({"files": self._recent_files[:10]}, handle, indent=2)
        except OSError:
            pass

    def _refresh_runtime_info(self) -> None:
        if not hasattr(self, "runtime_info_label"):
            return
        ffmpeg_state = "Found" if self._ffmpeg_available() else "Missing"
        self.runtime_info_label.setText(
            f"Version {self.APP_VERSION} | Schema v{self.PROJECT_SCHEMA_VERSION} | ffmpeg: {ffmpeg_state}"
        )

    def _refresh_recent_files_ui(self) -> None:
        if not hasattr(self, "recent_files_combo"):
            return
        self.recent_files_combo.blockSignals(True)
        self.recent_files_combo.clear()
        if self._recent_files:
            for path in self._recent_files:
                label = f"{Path(path).name}  ({path})"
                self.recent_files_combo.addItem(label, path)
            self.open_recent_button.setEnabled(True)
        else:
            self.recent_files_combo.addItem("No recent files", "")
            self.open_recent_button.setEnabled(False)
        self.recent_files_combo.blockSignals(False)

    def _remember_recent_file(self, path: str) -> None:
        resolved = str(Path(path).resolve())
        self._recent_files = [item for item in self._recent_files if item != resolved]
        self._recent_files.insert(0, resolved)
        self._recent_files = self._recent_files[:10]
        self._save_recent_files()
        self._refresh_recent_files_ui()

    def _show_about_dialog(self) -> None:
        QtWidgets.QMessageBox.information(
            self,
            "About IFS Animator",
            "\n".join(
                [
                    f"IFS Animator {self.APP_VERSION}",
                    f"Project schema v{self.PROJECT_SCHEMA_VERSION}",
                    "",
                    "Focused on iterative shape animation, stereo preview, and fast export.",
                    f"ffmpeg available: {'Yes' if self._ffmpeg_available() else 'No'}",
                ]
            ),
        )

    def _normalize_project_config(self, config: dict | None) -> dict:
        defaults = self._default_project_config()
        if not isinstance(config, dict):
            return defaults

        normalized = json.loads(json.dumps(config))
        project = normalized.get("project")
        if not isinstance(project, dict):
            project = {}
        try:
            schema_version = int(project.get("schema_version", 1) or 1)
        except (TypeError, ValueError):
            schema_version = 1
        project["app"] = str(project.get("app", "IFS Animator"))
        project["schema_version"] = self.PROJECT_SCHEMA_VERSION
        normalized["project"] = project

        material = normalized.get("material")
        if not isinstance(material, dict):
            material = {}
            normalized["material"] = material
        material.setdefault("preset", "Custom")

        view = normalized.get("view")
        if not isinstance(view, dict):
            view = {}
            normalized["view"] = view
        view.setdefault("audio_file", "")
        view.setdefault("stereo_border_enabled", False)
        view.setdefault("stereo_border_thickness", 1.0)
        view.setdefault("stereo_outline_enabled", False)
        view.setdefault("stereo_outline_thickness", 0.5)
        view.setdefault("stereo_crop_enabled", True)

        keyframes = normalized.get("keyframes")
        if not isinstance(keyframes, dict):
            keyframes = {}
            normalized["keyframes"] = keyframes
        items = keyframes.get("items")
        if not isinstance(items, list):
            items = []
            keyframes["items"] = items
        for item in items:
            if not isinstance(item, dict):
                continue
            if schema_version <= 1:
                try:
                    item["duration"] = max(0.05, float(item.get("duration", 1.0)))
                except (TypeError, ValueError):
                    item["duration"] = 1.0
            item_config = item.get("config")
            if not isinstance(item_config, dict):
                item_config = {}
                item["config"] = item_config
            camera_motion = item_config.get("camera_motion")
            if not isinstance(camera_motion, dict):
                camera_motion = {}
                item_config["camera_motion"] = camera_motion
            camera_motion.setdefault("zoom_delta", 0.0)
            camera_motion.setdefault("pitch_delta", 0.0)
            camera_motion.setdefault("yaw_turns", 0.0)

        merged = json.loads(json.dumps(defaults))
        for section_name, default_value in defaults.items():
            loaded_value = normalized.get(section_name)
            if isinstance(default_value, dict) and isinstance(loaded_value, dict):
                merged[section_name] = {**default_value, **loaded_value}
            elif loaded_value is not None:
                merged[section_name] = loaded_value
        return merged

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if isinstance(watched, QtWidgets.QWidget) and event.type() == QtCore.QEvent.Type.FocusIn:
            self._update_help_for(watched)
        return super().eventFilter(watched, event)

    def _register_help(self, widget: QtWidgets.QWidget, provider) -> None:
        self._help_texts[widget] = provider
        widget.installEventFilter(self)
        for signal_name in ("valueChanged", "currentTextChanged", "stateChanged", "textChanged"):
            signal = getattr(widget, signal_name, None)
            if signal is not None:
                signal.connect(lambda *_args, w=widget: self._update_help_for(w) if w.hasFocus() else None)

    def _help_text(self, widget: QtWidgets.QWidget) -> str:
        provider = self._help_texts.get(widget)
        if provider is None:
            current_index = self.tabs.currentIndex()
            if current_index >= 0:
                return self._tab_help_texts.get(
                    self.tabs.tabText(current_index),
                    "Select a control to see its effect on the animation.",
                )
            return "Select a control to see its effect on the animation."
        return provider() if callable(provider) else str(provider)

    def _update_help_for(self, widget: QtWidgets.QWidget | None = None) -> None:
        target = widget or self.focusWidget()
        if isinstance(target, QtWidgets.QWidget):
            current_tab = self.tabs.currentWidget()
            if current_tab is not None and not current_tab.isAncestorOf(target):
                target = current_tab
            text = self._help_text(target)
            self.help_label.setText(text)
            self.statusBar().showMessage(text)
        else:
            self._on_tab_changed(self.tabs.currentIndex())

    def _on_tab_changed(self, index: int) -> None:
        self._apply_main_splitter_layout()
        if index < 0:
            text = "Select a control to see its effect on the animation."
            self.help_label.setText(text)
            self.statusBar().showMessage(text)
            return
        current_tab = self.tabs.widget(index)
        focus_widget = self.focusWidget()
        if isinstance(focus_widget, QtWidgets.QWidget) and current_tab is not None and current_tab.isAncestorOf(focus_widget):
            text = self._help_text(focus_widget)
            self.help_label.setText(text)
            self.statusBar().showMessage(text)
            return
        text = self._tab_help_texts.get(self.tabs.tabText(index), "Select a control to see its effect on the animation.")
        self.help_label.setText(text)
        self.statusBar().showMessage(text)

    def _setup_help_texts(self) -> None:
        self._tab_help_texts = {
            "Shape": "Shape settings define the base mesh dimensions and density used for the entire animation.",
            "Material": "Material settings control color, transparency, hollow wireframe thickness, and overall scene brightness response.",
            "Lights": "Lights are global for the full animation. Select one light, switch it on or off, adjust its color, and move it in X, Y, Z.",
            "Animator": "Animator controls the selected keyframe segment. Transform and camera values here are interpolated across the animation.",
            "View / Render": "View and render settings control stereo mode, preview size, render size, quality, and export output.",
        }
        self._register_help(self.shape_combo, lambda: f"Shape: {self.shape_combo.currentText()}. Changes the base mesh used for the whole animation.")
        self._register_help(self.fold_mode_combo, lambda: f"Fold operator: {self.fold_mode_combo.currentText()}. Applies symmetry or mirroring to each iteration of the base shape.")
        self._register_help(self.fold_count_spin, lambda: f"Fold count: {self.fold_count_spin.value()}. Controls how many repeated copies are created for PolyFold or Symmetry.")
        self._register_help(self.size_x, lambda: f"Size X: {self.size_x.value():.3f}. Scales the global object width before any fractal iteration.")
        self._register_help(self.size_y, lambda: f"Size Y: {self.size_y.value():.3f}. Scales the global object depth/side size.")
        self._register_help(self.size_z, lambda: f"Size Z: {self.size_z.value():.3f}. Scales the global object height.")
        self._register_help(self.vertices_spin, lambda: f"Vertices target: {self.vertices_spin.value()}. Higher values increase mesh detail and preview/render cost.")
        self._register_help(self.faces_spin, lambda: f"Faces target: {self.faces_spin.value()}. Higher values produce smoother geometry but heavier rendering.")
        self._register_help(self.hollow_checkbox, lambda: "Wireframe/Hollow mode. When enabled, the object is drawn as thick material-colored edges instead of solid faces.")
        self._register_help(self.material_preset_combo, lambda: f"Material preset: {self.material_preset_combo.currentText()}. Applies a fast stylized material setup.")
        self._register_help(self.wire_thickness, lambda: f"Wire thickness: {self.wire_thickness.value():.3f}. Controls the 3D thickness of hollow edges.")
        self._register_help(self.alpha_slider, lambda: f"Transparency: {self.alpha_slider.value()/100.0:.2f}. Lower values reveal more of the inside structure.")
        self._register_help(self.color_button, lambda: f"Material color: RGB {self.color_button.color}. Sets the base visible color for the whole object.")
        self._register_help(self.gradient_enabled_checkbox, lambda: f"Iteration gradient is {'on' if self.gradient_enabled_checkbox.isChecked() else 'off'}. When on, each iteration gets its color from the scene gradient.")
        self._register_help(self.gradient_left_button, lambda: f"Gradient left color: RGB {self.gradient_left_button.color}. Used for the first iteration.")
        self._register_help(self.gradient_mid_button, lambda: f"Gradient middle color: RGB {self.gradient_mid_button.color}. Used for the middle of the iteration range.")
        self._register_help(self.gradient_right_button, lambda: f"Gradient right color: RGB {self.gradient_right_button.color}. Used for the last iteration.")
        self._register_help(self.gradient_speed, lambda: f"Color speed: {self.gradient_speed.value():.2f}. Higher values push the gradient faster through the iteration range while still ending on the right color.")
        self._register_help(self.ambient_spin, lambda: f"Ambient light: {self.ambient_spin.value():.2f}. Base light applied even when all scene lights are off.")
        self._register_help(self.diffuse_spin, lambda: f"Diffuse light: {self.diffuse_spin.value():.2f}. Controls how strongly lights brighten surfaces facing them.")
        self._register_help(self.light_combo, lambda: f"Selected light: {self.light_combo.currentText()}. Choose which global light to edit and drag in the preview.")
        self._register_help(self.light_enabled_checkbox, lambda: f"{self.light_combo.currentText()} is {'on' if self.light_enabled_checkbox.isChecked() else 'off'}. Disabled lights do not contribute to shading.")
        self._register_help(self.light_color_button, lambda: f"{self.light_combo.currentText()} color: RGB {self.light_color_button.color}. Changes the tint of that light source.")
        self._register_help(self.light_x, lambda: f"{self.light_combo.currentText()} X: {self.light_x.value():.3f}. Moves the selected light left/right in the scene.")
        self._register_help(self.light_y, lambda: f"{self.light_combo.currentText()} Y: {self.light_y.value():.3f}. Moves the selected light forward/back in the scene.")
        self._register_help(self.light_z, lambda: f"{self.light_combo.currentText()} Z: {self.light_z.value():.3f}. Moves the selected light up/down in the scene.")
        self._register_help(self.base_camera_x, lambda: f"Base camera target X: {self.base_camera_x.value():.3f}. Sets the global starting camera target.")
        self._register_help(self.base_camera_y, lambda: f"Base camera target Y: {self.base_camera_y.value():.3f}. Sets the global starting camera target depth.")
        self._register_help(self.base_camera_z, lambda: f"Base camera target Z: {self.base_camera_z.value():.3f}. Sets the global starting camera target height.")
        self._register_help(self.base_camera_distance, lambda: f"Base camera zoom: {self.base_camera_distance.value():.3f}. Sets the global starting zoom.")
        self._register_help(self.base_camera_elevation, lambda: f"Base camera pitch: {self.base_camera_elevation.value():.3f}. Sets the global starting pitch.")
        self._register_help(self.base_camera_azimuth, lambda: f"Base camera yaw: {self.base_camera_azimuth.value():.3f}. Sets the global starting yaw.")
        self._register_help(self.scale_x, lambda: f"Keyframe Scale X step: {self.scale_x.value():.3f}. 1.0 keeps the previous X scale; 1.1 increases it by 10% from the previous keyframe.")
        self._register_help(self.scale_y, lambda: f"Keyframe Scale Y step: {self.scale_y.value():.3f}. 1.0 keeps the previous Y scale; values above or below 1 scale relative to the previous keyframe.")
        self._register_help(self.scale_z, lambda: f"Keyframe Scale Z step: {self.scale_z.value():.3f}. 1.0 keeps the previous Z scale; values above or below 1 scale relative to the previous keyframe.")
        self._register_help(self.rotate_x, lambda: f"Keyframe Rotate X step: {self.rotate_x.value():.3f} deg. Adds this rotation on top of the previous keyframe result.")
        self._register_help(self.rotate_y, lambda: f"Keyframe Rotate Y step: {self.rotate_y.value():.3f} deg. Adds this rotation on top of the previous keyframe result.")
        self._register_help(self.rotate_z, lambda: f"Keyframe Rotate Z step: {self.rotate_z.value():.3f} deg. Adds this rotation on top of the previous keyframe result.")
        self._register_help(self.add_x, lambda: f"Keyframe Add X step: {self.add_x.value():.3f}. Offsets every iteration further along X from the previous keyframe result.")
        self._register_help(self.add_y, lambda: f"Keyframe Add Y step: {self.add_y.value():.3f}. Offsets every iteration further along Y from the previous keyframe result.")
        self._register_help(self.add_z, lambda: f"Keyframe Add Z step: {self.add_z.value():.3f}. Offsets every iteration further along Z from the previous keyframe result.")
        self._register_help(self.iterations_spin, lambda: f"Iterations step: {self.iterations_spin.value()}. 0 keeps the previous count; positive or negative values change it relative to the previous keyframe.")
        self._register_help(self.camera_zoom_delta, lambda: f"Zoom: {self.camera_zoom_delta.value():.3f}. Positive pulls back, negative zooms in over this segment.")
        self._register_help(self.camera_pitch_delta, lambda: f"Pitch: {self.camera_pitch_delta.value():.3f} deg. Tilts the camera over this segment from the previous camera result.")
        self._register_help(self.camera_yaw_turns, lambda: f"Yaw: {self.camera_yaw_turns.value():.3f} turns. 0.5 means half a revolution; -0.5 reverses it.")
        self._register_help(self.reset_camera_button, "Reset the camera for the selected keyframe back to the default centered view so the object becomes visible again.")
        self._register_help(self.frames_spin, lambda: f"Total frames: {self.frames_spin.value()}. Derived from all keyframe durations in sequence.")
        self._register_help(self.keyframe_frame_spin, lambda: f"Segment duration: {self.keyframe_frame_spin.value():.2f} seconds. Controls how long the selected keyframe segment lasts.")
        self._register_help(self.keyframe_easing_combo, lambda: f"Easing: {self.keyframe_easing_combo.currentText()}. Controls how motion accelerates between this keyframe and the next.")
        self._register_help(self.keyframe_table, "Keyframe table. Select a segment to edit its transform/camera values and preview its start/end frames.")
        self._register_help(self.play_button, lambda: f"Play preview at {self.fps_spin.value()} FPS. Runs the current animation through all keyframe segments.")
        self._register_help(self.stop_button, "Stop preview playback on the current frame.")
        self._register_help(self.fps_spin, lambda: f"Preview/render FPS: {self.fps_spin.value()}. Affects playback speed and MP4 export frame rate.")
        self._register_help(self.frame_slider, lambda: f"Current frame: {self.frame_slider.value()} of {self.frame_slider.maximum()}. Scrub to inspect the animation at that frame.")
        self._register_help(self.view_mode, lambda: f"View mode: {self.view_mode.currentText()}. Changes how the preview and render are presented per eye.")
        self._register_help(self.eye_separation, lambda: f"Eye separation: {self.eye_separation.value():.3f}. Stereo always uses one locked rig with two lenses; larger values increase depth/parallax.")
        self._register_help(self.stereo_window_spin, lambda: f"Stereo window: {self.stereo_window_spin.value():.1f}%. Shifts left and right eyes horizontally to tune convergence and viewing comfort before stereo export.")
        self._register_help(self.stereo_adjust_button, "Open a dedicated stereo adjustment window with reference previews so you can tune convergence before stereo export.")
        self._register_help(self.stereo_border_checkbox, lambda: f"Stereo border is {'on' if self.stereo_border_checkbox.isChecked() else 'off'}. Adds a white frame around each stereo eye to help judge the window effect.")
        self._register_help(self.stereo_border_thickness_spin, lambda: f"Stereo border thickness: {self.stereo_border_thickness_spin.value():.2f}%. Scales with eye size so preview and final render match proportionally.")
        self._register_help(self.stereo_outline_checkbox, lambda: f"Black outline is {'on' if self.stereo_outline_checkbox.isChecked() else 'off'}. Adds a separate black outer line around each stereo eye.")
        self._register_help(self.stereo_outline_thickness_spin, lambda: f"Black outline thickness: {self.stereo_outline_thickness_spin.value():.2f}%. Scales with eye size so preview and final render match proportionally.")
        self._register_help(self.stereo_crop_checkbox, lambda: f"Crop stereo window is {'on' if self.stereo_crop_checkbox.isChecked() else 'off'}. When enabled, stereo window adjustment reduces final image width instead of adding black matte.")
        self._register_help(self.preview_quality, lambda: f"Preview quality: {self.preview_quality.value()}%. Lower is faster; higher is more detailed.")
        self._register_help(self.background_color_button, lambda: f"Background color: RGB {self.background_color_button.color}. Sets the global preview and render background.")
        self._register_help(self.render_quality, lambda: f"Render quality: {self.render_quality.value()}%. Used for final PNG/MP4/image-sequence output.")
        self._register_help(self.preview_width, lambda: f"Preview width per eye: {self.preview_width.value()} px. Sets the preview resolution basis.")
        self._register_help(self.preview_height, lambda: f"Preview height per eye: {self.preview_height.value()} px. Sets the preview resolution basis.")
        self._register_help(self.render_width, lambda: f"Render width per eye: {self.render_width.value()} px. Stereo output doubles this width for left+right.")
        self._register_help(self.render_height, lambda: f"Render height per eye: {self.render_height.value()} px. Final PNG/MP4 height per eye.")
        self._register_help(self.transparent_export_checkbox, lambda: f"Transparent export is {'on' if self.transparent_export_checkbox.isChecked() else 'off'}. Affects PNG and image-sequence output, not MP4.")
        self._register_help(self.show_floor_checkbox, lambda: f"Floor/grid is {'shown' if self.show_floor_checkbox.isChecked() else 'hidden'}. Affects preview and render guidance.")
        self._register_help(self.render_button, "Render the current frame to a PNG using the current render resolution and stereo mode.")
        self._register_help(self.render_video_button, "Render the selected frame range to MP4 using the current animation and render settings.")
        self._register_help(self.render_sequence_button, "Render the selected frame range to individual PNG files.")
        self._register_help(self.audio_file_edit, "Optional audio file for MP4 render. If longer than the video, it is trimmed to match the render length.")
        self._register_help(self.audio_browse_button, "Browse for an optional MP3 or other supported audio file to mux into the MP4.")
        self._register_help(self.save_config_button, "Save the full project setup, including keyframes, to JSON.")
        self._register_help(self.load_config_button, "Load a project JSON. Missing fields keep current defaults.")
        self._register_help(self.reset_project_button, "Reset the entire project to a fresh default setup with one keyframe and the default camera.")
        self._register_help(self.keyframe_add_button, "Append a new keyframe segment after the current sequence using the current transform/camera values.")
        self._register_help(self.keyframe_insert_button, "Insert a new keyframe segment immediately after the selected one.")
        self._register_help(self.keyframe_duplicate_button, "Duplicate the selected keyframe segment and insert the copy after it.")
        self._register_help(self.keyframe_move_button, "Move the selected keyframe one step earlier in the sequence.")
        self._register_help(self.keyframe_move_down_button, "Move the selected keyframe one step later in the sequence.")
        self._register_help(self.keyframe_update_button, "Replace the selected keyframe's transform/camera values, duration, and easing with the current controls.")
        self._register_help(self.keyframe_remove_button, "Delete the selected keyframe segment from the animation sequence.")
        self._register_help(self.keyframe_use_current_button, "Set the selected keyframe duration to the number of frames remaining from the current playhead position.")
        self._on_tab_changed(self.tabs.currentIndex())

    def _load_selected_light_into_editor(self) -> None:
        index = self._selected_light_index()
        if not 0 <= index < len(self._light_data):
            return
        light = self._light_data[index]
        self._light_editor_guard = True
        self.light_enabled_checkbox.setChecked(bool(light["enabled"]))
        self.light_color_button.set_color(tuple(light["color"]))
        self.light_x.setValue(float(light["position"][0]))
        self.light_y.setValue(float(light["position"][1]))
        self.light_z.setValue(float(light["position"][2]))
        self._light_editor_guard = False

    def _store_light_editor(self) -> None:
        if self._light_editor_guard:
            return
        index = self._selected_light_index()
        if not 0 <= index < len(self._light_data):
            return
        self._light_data[index] = {
            "enabled": self.light_enabled_checkbox.isChecked(),
            "color": self.light_color_button.color,
            "position": (self.light_x.value(), self.light_y.value(), self.light_z.value()),
        }

    def _on_light_selection_changed(self) -> None:
        self._load_selected_light_into_editor()
        self._refresh_scene()

    def _on_light_editor_changed(self) -> None:
        self._store_light_editor()
        self._refresh_scene()

    def _light_colors(self) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
        return tuple(tuple(light["color"]) for light in self._light_data)

    def _light_positions(self) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        return tuple(tuple(float(value) for value in light["position"]) for light in self._light_data)

    def _light_enabled(self) -> tuple[bool, bool, bool, bool]:
        return tuple(bool(light["enabled"]) for light in self._light_data)

    def _lights_tab_active(self) -> bool:
        return self.tabs.tabText(self.tabs.currentIndex()) == "Lights"

    def _animator_tab_active(self) -> bool:
        return self.tabs.tabText(self.tabs.currentIndex()) == "Animator"

    def _current_frame_index(self) -> int:
        return self.frame_slider.value()

    def _keyframe_duration_seconds(self, keyframe: dict) -> float:
        return max(0.1, float(keyframe.get("duration", keyframe.get("frame", 1.0))))

    def _keyframe_duration(self, keyframe: dict) -> int:
        return max(1, int(round(self._keyframe_duration_seconds(keyframe) * self.fps_spin.value())))

    def _keyframe_starts(self) -> list[int]:
        starts: list[int] = []
        current = 0
        for keyframe in self._keyframes:
            starts.append(current)
            current += self._keyframe_duration(keyframe)
        return starts

    def _keyframe_total_frames(self) -> int:
        if not self._keyframes:
            return self.frames_spin.value()
        starts = self._keyframe_starts()
        last_duration = self._keyframe_duration(self._keyframes[-1])
        return max(1, starts[-1] + last_duration)

    def _update_animation_mode_ui(self) -> None:
        self.frames_spin.setEnabled(False)
        if self._keyframes:
            self.frames_spin.blockSignals(True)
            self.frames_spin.setValue(self._keyframe_total_frames())
            self.frames_spin.blockSignals(False)

    def _fixed_camera_config(self) -> dict:
        return {
            "center_x": 0.0,
            "center_y": 0.0,
            "center_z": 0.0,
            "distance": 12.0,
            "elevation": 20.0,
            "azimuth": 35.0,
            "fov": 60.0,
        }

    def _scene_config_from_widgets_static(self) -> dict:
        return {
            "shape": {
                "type": self.shape_combo.currentText(),
                "fold_mode": self.fold_mode_combo.currentText(),
                "fold_count": self.fold_count_spin.value(),
                "size_x": self.size_x.value(),
                "size_y": self.size_y.value(),
                "size_z": self.size_z.value(),
                "vertices": self.vertices_spin.value(),
                "faces": self.faces_spin.value(),
            },
            "material": {
                "preset": self.material_preset_combo.currentText(),
                "hollow": self.hollow_checkbox.isChecked(),
                "wire_thickness": self.wire_thickness.value(),
                "alpha": self.alpha_slider.value(),
                "color": list(self.color_button.color),
                "gradient_enabled": self.gradient_enabled_checkbox.isChecked(),
                "gradient_left": list(self.gradient_left_button.color),
                "gradient_mid": list(self.gradient_mid_button.color),
                "gradient_right": list(self.gradient_right_button.color),
                "gradient_speed": self.gradient_speed.value(),
                "ambient": self.ambient_spin.value(),
                "diffuse": self.diffuse_spin.value(),
                "lights": [
                    {
                        "enabled": bool(light["enabled"]),
                        "color": list(light["color"]),
                        "position": [float(value) for value in light["position"]],
                    }
                    for light in self._light_data
                ],
            },
            "transform": {
                "scale_x": self._base_segment_config.get("transform", {}).get("scale_x", self.scale_x.value()),
                "scale_y": self._base_segment_config.get("transform", {}).get("scale_y", self.scale_y.value()),
                "scale_z": self._base_segment_config.get("transform", {}).get("scale_z", self.scale_z.value()),
                "rotate_x": self._base_segment_config.get("transform", {}).get("rotate_x", self.rotate_x.value()),
                "rotate_y": self._base_segment_config.get("transform", {}).get("rotate_y", self.rotate_y.value()),
                "rotate_z": self._base_segment_config.get("transform", {}).get("rotate_z", self.rotate_z.value()),
                "add_x": self._base_segment_config.get("transform", {}).get("add_x", self.add_x.value()),
                "add_y": self._base_segment_config.get("transform", {}).get("add_y", self.add_y.value()),
                "add_z": self._base_segment_config.get("transform", {}).get("add_z", self.add_z.value()),
                "iterations": self._base_segment_config.get("transform", {}).get("iterations", self.iterations_spin.value()),
            },
            "camera": self._fixed_camera_config(),
            "camera_motion": {
                "zoom_delta": 0.0,
                "pitch_delta": 0.0,
                "yaw_turns": 0.0,
            },
            "view": {
                "mode": self.view_mode.currentText(),
                "eye_separation": self.eye_separation.value(),
                "stereo_window": self.stereo_window_spin.value(),
                "stereo_border_enabled": self.stereo_border_checkbox.isChecked(),
                "stereo_border_thickness": self.stereo_border_thickness_spin.value(),
                "stereo_outline_enabled": self.stereo_outline_checkbox.isChecked(),
                "stereo_outline_thickness": self.stereo_outline_thickness_spin.value(),
                "stereo_crop_enabled": self.stereo_crop_checkbox.isChecked(),
                "background_color": list(self.background_color_button.color),
                "show_floor": self.show_floor_checkbox.isChecked(),
            },
        }

    def _keyframe_state_from_widgets(self) -> dict:
        return {
            "transform": {
                "scale_x": self.scale_x.value(),
                "scale_y": self.scale_y.value(),
                "scale_z": self.scale_z.value(),
                "rotate_x": self.rotate_x.value(),
                "rotate_y": self.rotate_y.value(),
                "rotate_z": self.rotate_z.value(),
                "add_x": self.add_x.value(),
                "add_y": self.add_y.value(),
                "add_z": self.add_z.value(),
                "iterations": self.iterations_spin.value(),
            },
            "camera": self._fixed_camera_config(),
            "camera_motion": {
                "zoom_delta": self.camera_zoom_delta.value(),
                "pitch_delta": self.camera_pitch_delta.value(),
                "yaw_turns": self.camera_yaw_turns.value(),
            },
        }

    def _apply_material_preset(self, preset_name: str) -> None:
        if preset_name == "Custom":
            return
        preset = self.MATERIAL_PRESETS.get(preset_name)
        if preset is None:
            return
        self._material_preset_guard = True
        self.hollow_checkbox.setChecked(bool(preset["hollow"]))
        self.wire_thickness.setValue(float(preset["wire_thickness"]))
        self.alpha_slider.setValue(int(preset["alpha"]))
        self.color_button.set_color(tuple(int(channel) for channel in preset["color"]))
        self.ambient_spin.setValue(float(preset["ambient"]))
        self.diffuse_spin.setValue(float(preset["diffuse"]))
        self._material_preset_guard = False

    def _mark_material_preset_custom(self) -> None:
        if self._material_preset_guard:
            return
        if self.material_preset_combo.currentText() != "Custom":
            self.material_preset_combo.blockSignals(True)
            self.material_preset_combo.setCurrentText("Custom")
            self.material_preset_combo.blockSignals(False)

    def _ffmpeg_available(self) -> bool:
        return shutil.which("ffmpeg") is not None

    def _browse_audio_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Audio File",
            "",
            "Audio Files (*.mp3 *.wav *.m4a *.aac *.flac *.ogg);;All Files (*.*)",
        )
        if not path:
            return
        self._audio_path = path
        self.audio_file_edit.setText(path)

    def _mux_audio_into_mp4(self, video_path: str) -> bool:
        audio_path = self.audio_file_edit.text().strip() or self._audio_path
        if not audio_path:
            return True
        if not self._ffmpeg_available():
            self.statusBar().showMessage("ffmpeg not found in PATH. MP4 was rendered without audio.", 7000)
            return True
        output_path = str(Path(video_path).with_name(f"{Path(video_path).stem}_with_audio{Path(video_path).suffix}"))
        command = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-i",
            audio_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            output_path,
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            self.statusBar().showMessage("Audio mux failed. MP4 was rendered without audio.", 7000)
            return False
        shutil.move(output_path, video_path)
        return True

    def _neutral_keyframe_state(self) -> dict:
        return {
            "transform": {
                "scale_x": 1.0,
                "scale_y": 1.0,
                "scale_z": 1.0,
                "rotate_x": 0.0,
                "rotate_y": 0.0,
                "rotate_z": 0.0,
                "add_x": 0.0,
                "add_y": 0.0,
                "add_z": 0.0,
                "iterations": 0,
            },
            "camera": self._fixed_camera_config(),
            "camera_motion": {
                "zoom_delta": 0.0,
                "pitch_delta": 0.0,
                "yaw_turns": 0.0,
            },
        }

    def _scene_config_for_frame(self, frame: int | None = None) -> dict:
        if not self._keyframes:
            self._keyframes = [{"duration": max(1, self.frames_spin.value()), "easing": "Linear", "config": self._neutral_keyframe_state()}]
        return self._interpolated_keyframe_scene(frame if frame is not None else self._current_frame_index())

    @staticmethod
    def _lerp(start: float, end: float, t: float) -> float:
        return start + (end - start) * t

    @staticmethod
    def _lerp_color(start: list[int], end: list[int], t: float) -> list[int]:
        return [int(round(start[index] + (end[index] - start[index]) * t)) for index in range(3)]

    @staticmethod
    def _apply_easing(t: float, easing: str) -> float:
        t = float(np.clip(t, 0.0, 1.0))
        if easing == "Ease In":
            return t * t
        if easing == "Ease Out":
            return 1.0 - (1.0 - t) * (1.0 - t)
        if easing == "Ease In Out":
            return 2.0 * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 2) / 2.0
        if easing == "Hold":
            return 0.0
        return t

    def _resolved_segment_endpoint(self, start_config: dict, keyframe_config: dict) -> dict:
        resolved = json.loads(json.dumps(start_config))
        start_transform = start_config.get("transform", {})
        step_transform = keyframe_config.get("transform", {})
        resolved["transform"] = {
            "scale_x": float(start_transform.get("scale_x", 1.0)) * float(step_transform.get("scale_x", 1.0)),
            "scale_y": float(start_transform.get("scale_y", 1.0)) * float(step_transform.get("scale_y", 1.0)),
            "scale_z": float(start_transform.get("scale_z", 1.0)) * float(step_transform.get("scale_z", 1.0)),
            "rotate_x": float(start_transform.get("rotate_x", 0.0)) + float(step_transform.get("rotate_x", 0.0)),
            "rotate_y": float(start_transform.get("rotate_y", 0.0)) + float(step_transform.get("rotate_y", 0.0)),
            "rotate_z": float(start_transform.get("rotate_z", 0.0)) + float(step_transform.get("rotate_z", 0.0)),
            "add_x": float(start_transform.get("add_x", 0.0)) + float(step_transform.get("add_x", 0.0)),
            "add_y": float(start_transform.get("add_y", 0.0)) + float(step_transform.get("add_y", 0.0)),
            "add_z": float(start_transform.get("add_z", 0.0)) + float(step_transform.get("add_z", 0.0)),
            "iterations": max(1, int(start_transform.get("iterations", 1)) + int(step_transform.get("iterations", 0))),
        }
        motion = keyframe_config.get("camera_motion", {})
        resolved["camera"]["distance"] = float(start_config["camera"].get("distance", 12.0)) + float(motion.get("zoom_delta", 0.0))
        resolved["camera"]["elevation"] = float(start_config["camera"].get("elevation", 20.0)) + float(motion.get("pitch_delta", 0.0))
        resolved["camera"]["azimuth"] = float(start_config["camera"].get("azimuth", 35.0)) + float(motion.get("yaw_turns", 0.0)) * 360.0
        resolved["camera"]["center_x"] = float(start_config["camera"].get("center_x", 0.0))
        resolved["camera"]["center_y"] = float(start_config["camera"].get("center_y", 0.0))
        resolved["camera"]["center_z"] = float(start_config["camera"].get("center_z", 0.0))
        resolved["camera"]["fov"] = float(start_config["camera"].get("fov", 60.0))
        resolved["camera_motion"] = {
            "zoom_delta": 0.0,
            "pitch_delta": 0.0,
            "yaw_turns": 0.0,
        }
        return resolved

    def _segment_start_config(self, index: int) -> dict:
        config = json.loads(json.dumps(self._base_segment_config))
        for completed in range(index):
            config = self._resolved_segment_endpoint(config, self._keyframes[completed]["config"])
        return config

    def _interpolated_keyframe_scene(self, frame: int) -> dict:
        base_scene = self._scene_config_from_widgets_static()
        ordered = self._keyframes
        starts = self._keyframe_starts()
        if not ordered:
            return base_scene

        segment_index = len(ordered) - 1
        for index, start in enumerate(starts):
            duration = self._keyframe_duration(ordered[index])
            if start <= frame < start + duration:
                segment_index = index
                break

        start_config = self._segment_start_config(segment_index)
        end_config = self._resolved_segment_endpoint(start_config, ordered[segment_index]["config"])
        duration = self._keyframe_duration(ordered[segment_index])
        local_frame = min(max(0, frame - starts[segment_index]), max(0, duration - 1))
        t = 1.0 if duration <= 1 else local_frame / float(duration - 1)
        t = self._apply_easing(t, ordered[segment_index].get("easing", "Linear"))

        scene = json.loads(json.dumps(base_scene))
        scene["transform"] = {
            key: (
                int(round(self._lerp(float(start_config["transform"][key]), float(end_config["transform"][key]), t)))
                if key == "iterations"
                else self._lerp(float(start_config["transform"][key]), float(end_config["transform"][key]), t)
            )
            for key in ("scale_x", "scale_y", "scale_z", "rotate_x", "rotate_y", "rotate_z", "add_x", "add_y", "add_z", "iterations")
        }
        scene["camera"] = {
            key: self._lerp(float(start_config["camera"][key]), float(end_config["camera"][key]), t)
            for key in ("center_x", "center_y", "center_z", "distance", "elevation", "azimuth", "fov")
        }
        return scene

    def _refresh_keyframe_list(self) -> None:
        self._keyframe_guard = True
        self.keyframe_table.setRowCount(len(self._keyframes) + 1)
        base_values = ["Base", "Base", "-", "-"]
        for column, value in enumerate(base_values):
            item = QtWidgets.QTableWidgetItem(value)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            item.setForeground(QtGui.QBrush(QtGui.QColor("#f4f7fb")))
            item.setBackground(QtGui.QBrush(QtGui.QColor("#2f4858")))
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            self.keyframe_table.setItem(0, column, item)
        starts = self._keyframe_starts()
        for index, keyframe in enumerate(self._keyframes, start=1):
            start = starts[index - 1]
            duration = self._keyframe_duration(keyframe)
            end = start + duration - 1
            values = [str(start), str(end), f"{self._keyframe_duration_seconds(keyframe):.2f}", str(keyframe.get("easing", "Linear"))]
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.keyframe_table.setItem(index, column, item)
        self._keyframe_guard = False

    def _on_keyframe_selection_changed(self) -> None:
        if self._keyframe_guard:
            return
        row = self._selected_table_row()
        if row is None:
            return
        if row == 0:
            self._apply_base_to_controls()
            self._update_selection_mode_ui()
            if self.frame_slider.value() != 0:
                self.frame_slider.setValue(0)
            else:
                self._refresh_scene()
            return
        index = row - 1
        starts = self._keyframe_starts()
        frame = starts[index]
        self.keyframe_frame_spin.setValue(self._keyframe_duration_seconds(self._keyframes[index]))
        self.keyframe_easing_combo.setCurrentText(self._keyframes[index].get("easing", "Linear"))
        self._apply_selected_keyframe_to_controls()
        self._update_selection_mode_ui()
        if self.frame_slider.value() != frame:
            self.frame_slider.setValue(frame)
        else:
            self._refresh_scene()

    def _selected_keyframe_index(self) -> int | None:
        row = self._selected_table_row()
        if row is None or row == 0:
            return None
        index = row - 1
        if index >= len(self._keyframes):
            return None
        return index

    def _add_keyframe(self) -> None:
        snapshot = {
            "duration": float(self.keyframe_frame_spin.value()),
            "easing": self.keyframe_easing_combo.currentText(),
            "config": self._keyframe_state_from_widgets() if self._selected_keyframe_index() is not None else self._neutral_keyframe_state(),
        }
        self._keyframes.append(snapshot)
        self._update_animation_mode_ui()
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(len(self._keyframes))
        self._sync_frame_bounds()

    def _update_selected_keyframe(self) -> None:
        index = self._selected_keyframe_index()
        if index is None:
            return
        self._keyframes[index] = {
            "duration": float(self.keyframe_frame_spin.value()),
            "easing": self.keyframe_easing_combo.currentText(),
            "config": self._keyframe_state_from_widgets(),
        }
        self._update_animation_mode_ui()
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(index + 1)
        self._sync_frame_bounds()

    def _sync_selected_keyframe_from_controls(self) -> None:
        if self._live_keyframe_sync_guard or self._keyframe_guard:
            return
        row = self._selected_table_row()
        if row is None:
            return
        self._live_keyframe_sync_guard = True
        if row == 0:
            self._base_segment_config = {
                "transform": {
                    "scale_x": self.scale_x.value(),
                    "scale_y": self.scale_y.value(),
                    "scale_z": self.scale_z.value(),
                    "rotate_x": self.rotate_x.value(),
                    "rotate_y": self.rotate_y.value(),
                    "rotate_z": self.rotate_z.value(),
                    "add_x": self.add_x.value(),
                    "add_y": self.add_y.value(),
                    "add_z": self.add_z.value(),
                    "iterations": self.iterations_spin.value(),
                },
                "camera": {
                    "center_x": self.camera_x.value(),
                    "center_y": self.camera_y.value(),
                    "center_z": self.camera_z.value(),
                    "distance": self.camera_distance.value(),
                    "elevation": self.camera_elevation.value(),
                    "azimuth": self.camera_azimuth.value(),
                    "fov": self._camera_fov,
                },
                "camera_motion": {"zoom_delta": 0.0, "pitch_delta": 0.0, "yaw_turns": 0.0},
            }
        else:
            index = row - 1
            if 0 <= index < len(self._keyframes):
                self._keyframes[index] = {
                    "duration": float(self.keyframe_frame_spin.value()),
                    "easing": self.keyframe_easing_combo.currentText(),
                    "config": self._keyframe_state_from_widgets(),
                }
        self._update_animation_mode_ui()
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(row)
        self._live_keyframe_sync_guard = False

    def _duplicate_selected_keyframe(self) -> None:
        index = self._selected_keyframe_index()
        if index is None:
            return
        duplicate = json.loads(json.dumps(self._keyframes[index]))
        duplicate["duration"] = self.keyframe_frame_spin.value()
        duplicate["easing"] = self.keyframe_easing_combo.currentText()
        self._keyframes.insert(index + 1, duplicate)
        self._update_animation_mode_ui()
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(index + 2)
        self._sync_frame_bounds()

    def _move_selected_keyframe(self) -> None:
        index = self._selected_keyframe_index()
        if index is None or index == 0:
            return
        self._keyframes[index - 1], self._keyframes[index] = self._keyframes[index], self._keyframes[index - 1]
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(index)
        self._sync_frame_bounds()

    def _move_selected_keyframe_down(self) -> None:
        index = self._selected_keyframe_index()
        if index is None or index >= len(self._keyframes) - 1:
            return
        self._keyframes[index + 1], self._keyframes[index] = self._keyframes[index], self._keyframes[index + 1]
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(index + 2)
        self._sync_frame_bounds()

    def _insert_keyframe_after_selected(self) -> None:
        index = self._selected_keyframe_index()
        if index is None:
            self._add_keyframe()
            return
        self._keyframes.insert(
            index + 1,
            {
                "duration": float(self.keyframe_frame_spin.value()),
                "easing": self.keyframe_easing_combo.currentText(),
                "config": self._keyframe_state_from_widgets(),
            },
        )
        self._update_animation_mode_ui()
        self._refresh_keyframe_list()
        self.keyframe_table.selectRow(index + 2)
        self._sync_frame_bounds()

    def _remove_selected_keyframe(self) -> None:
        index = self._selected_keyframe_index()
        if index is None:
            return
        del self._keyframes[index]
        self._update_animation_mode_ui()
        self._refresh_keyframe_list()
        if self._keyframes:
            self.keyframe_table.selectRow(min(index + 1, len(self._keyframes)))
        else:
            self.keyframe_table.selectRow(0)
            self._set_preview_label_image(self.keyframe_start_preview, None, "Segment Start")
            self._set_preview_label_image(self.keyframe_end_preview, None, "Segment End")
        self._sync_frame_bounds()

    def _load_base_camera_into_editor(self) -> None:
        camera = self._base_segment_config["camera"]
        self.base_camera_x.setValue(float(camera.get("center_x", 0.0)))
        self.base_camera_y.setValue(float(camera.get("center_y", 0.0)))
        self.base_camera_z.setValue(float(camera.get("center_z", 0.0)))
        self.base_camera_distance.setValue(float(camera.get("distance", 12.0)))
        self.base_camera_elevation.setValue(float(camera.get("elevation", 20.0)))
        self.base_camera_azimuth.setValue(float(camera.get("azimuth", 35.0)))

    def _sync_base_camera_from_controls(self) -> None:
        self._base_segment_config["camera"] = {
            "center_x": self.base_camera_x.value(),
            "center_y": self.base_camera_y.value(),
            "center_z": self.base_camera_z.value(),
            "distance": self.base_camera_distance.value(),
            "elevation": self.base_camera_elevation.value(),
            "azimuth": self.base_camera_azimuth.value(),
            "fov": self._camera_fov,
        }
        self._refresh_scene()
        self._update_keyframe_preview_panels()

    def _save_current_entry(self) -> None:
        if self._base_row_selected():
            self._sync_selected_keyframe_from_controls()
            self._refresh_scene()
            self._update_keyframe_preview_panels()
            return
        self._update_selected_keyframe()

    def _apply_base_to_controls(self) -> None:
        scene = self._base_segment_config
        transform = scene["transform"]
        camera = scene["camera"]

        self.scale_x.setValue(float(transform.get("scale_x", self.scale_x.value())))
        self.scale_y.setValue(float(transform.get("scale_y", self.scale_y.value())))
        self.scale_z.setValue(float(transform.get("scale_z", self.scale_z.value())))
        self.rotate_x.setValue(float(transform.get("rotate_x", self.rotate_x.value())))
        self.rotate_y.setValue(float(transform.get("rotate_y", self.rotate_y.value())))
        self.rotate_z.setValue(float(transform.get("rotate_z", self.rotate_z.value())))
        self.add_x.setValue(float(transform.get("add_x", self.add_x.value())))
        self.add_y.setValue(float(transform.get("add_y", self.add_y.value())))
        self.add_z.setValue(float(transform.get("add_z", self.add_z.value())))
        self.iterations_spin.setValue(int(transform.get("iterations", self.iterations_spin.value())))

        self._restoring_camera = True
        self.camera_x.setValue(float(camera.get("center_x", 0.0)))
        self.camera_y.setValue(float(camera.get("center_y", 0.0)))
        self.camera_z.setValue(float(camera.get("center_z", 0.0)))
        self.camera_distance.setValue(float(camera.get("distance", 12.0)))
        self.camera_elevation.setValue(float(camera.get("elevation", 20.0)))
        self.camera_azimuth.setValue(float(camera.get("azimuth", 35.0)))
        self._camera_fov = float(camera.get("fov", 60.0))
        self._load_base_camera_into_editor()
        self.camera_zoom_delta.setValue(0.0)
        self.camera_pitch_delta.setValue(0.0)
        self.camera_yaw_turns.setValue(0.0)
        self._restoring_camera = False

    def _apply_selected_keyframe_to_controls(self) -> None:
        index = self._selected_keyframe_index()
        if index is None:
            return
        keyframe = self._keyframes[index]
        self.keyframe_frame_spin.setValue(self._keyframe_duration_seconds(keyframe))
        scene = keyframe["config"]
        transform = scene["transform"]
        camera_motion = scene.get("camera_motion", {})

        self.scale_x.setValue(float(transform.get("scale_x", self.scale_x.value())))
        self.scale_y.setValue(float(transform.get("scale_y", self.scale_y.value())))
        self.scale_z.setValue(float(transform.get("scale_z", self.scale_z.value())))
        self.rotate_x.setValue(float(transform.get("rotate_x", self.rotate_x.value())))
        self.rotate_y.setValue(float(transform.get("rotate_y", self.rotate_y.value())))
        self.rotate_z.setValue(float(transform.get("rotate_z", self.rotate_z.value())))
        self.add_x.setValue(float(transform.get("add_x", self.add_x.value())))
        self.add_y.setValue(float(transform.get("add_y", self.add_y.value())))
        self.add_z.setValue(float(transform.get("add_z", self.add_z.value())))
        self.iterations_spin.setValue(int(transform.get("iterations", self.iterations_spin.value())))

        self._restoring_camera = True
        fixed_camera = self._base_segment_config["camera"]
        self.camera_x.setValue(float(fixed_camera["center_x"]))
        self.camera_y.setValue(float(fixed_camera["center_y"]))
        self.camera_z.setValue(float(fixed_camera["center_z"]))
        self.camera_distance.setValue(float(fixed_camera["distance"]))
        self.camera_elevation.setValue(float(fixed_camera["elevation"]))
        self.camera_azimuth.setValue(float(fixed_camera["azimuth"]))
        self._camera_fov = float(fixed_camera["fov"])
        self.camera_zoom_delta.setValue(float(camera_motion.get("zoom_delta", 0.0)))
        self.camera_pitch_delta.setValue(float(camera_motion.get("pitch_delta", 0.0)))
        self.camera_yaw_turns.setValue(float(camera_motion.get("yaw_turns", 0.0)))
        self._restoring_camera = False

    def _update_selection_mode_ui(self) -> None:
        base_selected = self._base_row_selected()
        self.keyframe_frame_spin.setEnabled(not base_selected)
        self.keyframe_easing_combo.setEnabled(not base_selected)
        self.keyframe_use_current_button.setEnabled(not base_selected)
        self.keyframe_duplicate_button.setEnabled(not base_selected)
        self.keyframe_move_button.setEnabled(not base_selected and self._selected_keyframe_index() not in (None, 0))
        self.keyframe_move_down_button.setEnabled(not base_selected and self._selected_keyframe_index() is not None)
        self.keyframe_update_button.setEnabled(not base_selected)
        self.keyframe_remove_button.setEnabled(not base_selected)
        self.frames_spin.setEnabled(False)

        self.camera_x.setEnabled(base_selected)
        self.camera_y.setEnabled(base_selected)
        self.camera_z.setEnabled(base_selected)
        self.camera_distance.setEnabled(base_selected)
        self.camera_elevation.setEnabled(base_selected)
        self.camera_azimuth.setEnabled(base_selected)
        self.camera_zoom_delta.setEnabled(not base_selected)
        self.camera_pitch_delta.setEnabled(not base_selected)
        self.camera_yaw_turns.setEnabled(not base_selected)

        if base_selected:
            self.camera_note.setText("Base selection edits the starting transform and starting camera.")
            self.camera_zoom_label.setText("Base Zoom")
            self.camera_pitch_label.setText("Base Pitch")
            self.camera_yaw_label.setText("Base Yaw")
            self.iterations_spin.setRange(1, 60)
        else:
            self.camera_note.setText("Keyframe selection edits segment transform plus camera movement from the previous camera result.")
            self.camera_zoom_label.setText("Zoom")
            self.camera_pitch_label.setText("Pitch")
            self.camera_yaw_label.setText("Yaw")
            self.iterations_spin.setRange(-60, 60)

    def _segment_frame_bounds(self, index: int) -> tuple[int, int] | None:
        if not 0 <= index < len(self._keyframes):
            return None
        starts = self._keyframe_starts()
        start = starts[index]
        end = start + self._keyframe_duration(self._keyframes[index]) - 1
        return start, end

    def _set_preview_label_image(self, label: QtWidgets.QLabel, image: QtGui.QImage | None, title: str) -> None:
        if image is None:
            label.setPixmap(QtGui.QPixmap())
            label.setText(title)
            return
        pixmap = QtGui.QPixmap.fromImage(image).scaled(
            label.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        label.setPixmap(pixmap)
        label.setText("")

    def _update_keyframe_preview_panels(self) -> None:
        index = self._selected_keyframe_index()
        if index is None:
            self._set_preview_label_image(self.keyframe_start_preview, None, "Segment Start")
            self._set_preview_label_image(self.keyframe_end_preview, None, "Segment End")
            return
        bounds = self._segment_frame_bounds(index)
        if bounds is None:
            return
        start_frame, end_frame = bounds
        original_frame = self.frame_slider.value()
        try:
            start_image = self._render_current_frame_image(start_frame)
            end_image = self._render_current_frame_image(end_frame)
        except Exception:
            start_image = None
            end_image = None
        finally:
            self.frame_slider.setValue(min(original_frame, self.frame_slider.maximum()))
            self._refresh_scene()
        self._set_preview_label_image(self.keyframe_start_preview, start_image, "Segment Start")
        self._set_preview_label_image(self.keyframe_end_preview, end_image, "Segment End")

    def _wire_updates(self) -> None:
        widgets = [
            self.shape_combo, self.fold_mode_combo, self.fold_count_spin, self.size_x, self.size_y, self.size_z, self.vertices_spin, self.faces_spin,
            self.hollow_checkbox, self.wire_thickness, self.alpha_slider, self.ambient_spin, self.diffuse_spin,
            self.scale_x, self.scale_y, self.scale_z, self.rotate_x, self.rotate_y, self.rotate_z,
            self.add_x, self.add_y, self.add_z, self.iterations_spin,
            self.frames_spin,
            self.frame_slider,
            self.camera_x, self.camera_y, self.camera_z, self.camera_distance, self.camera_elevation, self.camera_azimuth,
            self.camera_zoom_delta, self.camera_pitch_delta, self.camera_yaw_turns,
            self.view_mode, self.eye_separation, self.stereo_window_spin, self.stereo_border_checkbox, self.stereo_border_thickness_spin, self.stereo_outline_checkbox, self.stereo_outline_thickness_spin, self.preview_quality, self.render_quality,
            self.preview_width, self.preview_height, self.render_width, self.render_height, self.transparent_export_checkbox, self.show_floor_checkbox,
        ]
        for widget in widgets:
            signal = getattr(widget, "valueChanged", None) or getattr(widget, "currentTextChanged", None) or getattr(widget, "stateChanged", None)
            signal.connect(self._refresh_scene)
            if widget in {
                self.scale_x, self.scale_y, self.scale_z,
                self.rotate_x, self.rotate_y, self.rotate_z,
                self.add_x, self.add_y, self.add_z,
                self.iterations_spin,
                self.camera_x, self.camera_y, self.camera_z,
                self.camera_distance, self.camera_elevation, self.camera_azimuth,
                self.camera_zoom_delta, self.camera_pitch_delta, self.camera_yaw_turns,
            }:
                signal.connect(self._sync_selected_keyframe_from_controls)

        self.color_button.color_changed.connect(lambda _color: self._refresh_scene())
        self.gradient_enabled_checkbox.stateChanged.connect(self._refresh_scene)
        self.gradient_left_button.color_changed.connect(lambda _color: self._refresh_scene())
        self.gradient_mid_button.color_changed.connect(lambda _color: self._refresh_scene())
        self.gradient_right_button.color_changed.connect(lambda _color: self._refresh_scene())
        self.gradient_speed.valueChanged.connect(self._refresh_scene)
        self.background_color_button.color_changed.connect(lambda _color: self._refresh_scene())
        self.material_preset_combo.currentTextChanged.connect(self._apply_material_preset)
        self.hollow_checkbox.stateChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.wire_thickness.valueChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.alpha_slider.valueChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.color_button.color_changed.connect(lambda _color: self._mark_material_preset_custom())
        self.gradient_enabled_checkbox.stateChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.gradient_left_button.color_changed.connect(lambda _color: self._mark_material_preset_custom())
        self.gradient_mid_button.color_changed.connect(lambda _color: self._mark_material_preset_custom())
        self.gradient_right_button.color_changed.connect(lambda _color: self._mark_material_preset_custom())
        self.gradient_speed.valueChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.ambient_spin.valueChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.diffuse_spin.valueChanged.connect(lambda _value: self._mark_material_preset_custom())
        self.alpha_slider.valueChanged.connect(self._update_alpha_label)
        self.preview_width.valueChanged.connect(self._apply_preview_size)
        self.preview_height.valueChanged.connect(self._apply_preview_size)
        self.view_mode.currentTextChanged.connect(self._apply_preview_size)
        self.view_mode.currentTextChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.view_mode.currentTextChanged.connect(lambda _value: self._update_stereo_window_ui())
        self.eye_separation.valueChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_window_spin.valueChanged.connect(lambda _value: self._refresh_scene())
        self.stereo_window_spin.valueChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_border_checkbox.stateChanged.connect(lambda _value: self._update_stereo_window_ui())
        self.stereo_border_checkbox.stateChanged.connect(self._refresh_scene)
        self.stereo_border_checkbox.stateChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_border_thickness_spin.valueChanged.connect(lambda _value: self._refresh_scene())
        self.stereo_border_thickness_spin.valueChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_outline_checkbox.stateChanged.connect(lambda _value: self._update_stereo_window_ui())
        self.stereo_outline_checkbox.stateChanged.connect(self._refresh_scene)
        self.stereo_outline_checkbox.stateChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_outline_thickness_spin.valueChanged.connect(lambda _value: self._refresh_scene())
        self.stereo_outline_thickness_spin.valueChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_crop_checkbox.stateChanged.connect(self._refresh_scene)
        self.stereo_crop_checkbox.stateChanged.connect(lambda _value: self._update_keyframe_preview_panels())
        self.stereo_adjust_button.clicked.connect(self._open_stereo_window_dialog)
        self.view_mode.currentTextChanged.connect(lambda _value: self._mark_export_preset_custom())
        self.render_width.valueChanged.connect(lambda _value: self._mark_export_preset_custom())
        self.render_height.valueChanged.connect(lambda _value: self._mark_export_preset_custom())
        self.frames_spin.valueChanged.connect(self._sync_frame_bounds)
        self.fps_spin.valueChanged.connect(self._sync_frame_bounds)
        self.play_button.clicked.connect(self._play)
        self.stop_button.clicked.connect(self._stop)
        self.render_button.clicked.connect(self._render_png)
        self.render_video_button.clicked.connect(self._render_mp4)
        self.render_sequence_button.clicked.connect(self._render_image_sequence)
        self.apply_export_preset_button.clicked.connect(self._apply_export_preset)
        self.audio_browse_button.clicked.connect(self._browse_audio_file)
        self.audio_file_edit.textChanged.connect(lambda text: setattr(self, "_audio_path", text.strip()))
        self.reset_camera_button.clicked.connect(self._reset_camera)
        self.save_config_button.clicked.connect(self._save_config)
        self.load_config_button.clicked.connect(self._load_config)
        self.open_recent_button.clicked.connect(self._open_recent_config)
        self.load_starter_button.clicked.connect(self._load_starter_project)
        self.about_button.clicked.connect(self._show_about_dialog)
        self.reset_project_button.clicked.connect(self._reset_project)
        self.keyframe_use_current_button.clicked.connect(
            lambda: self.keyframe_frame_spin.setValue(max(0.1, (self.frames_spin.value() - self._current_frame_index()) / max(1, self.fps_spin.value())))
        )
        self.keyframe_frame_spin.valueChanged.connect(self._sync_selected_keyframe_from_controls)
        self.keyframe_easing_combo.currentTextChanged.connect(self._sync_selected_keyframe_from_controls)
        self.quick_add_button.clicked.connect(self._add_keyframe)
        self.quick_save_button.clicked.connect(self._save_current_entry)
        self.keyframe_add_button.clicked.connect(self._add_keyframe)
        self.keyframe_insert_button.clicked.connect(self._insert_keyframe_after_selected)
        self.keyframe_duplicate_button.clicked.connect(self._duplicate_selected_keyframe)
        self.keyframe_move_button.clicked.connect(self._move_selected_keyframe)
        self.keyframe_move_down_button.clicked.connect(self._move_selected_keyframe_down)
        self.keyframe_update_button.clicked.connect(self._update_selected_keyframe)
        self.keyframe_remove_button.clicked.connect(self._remove_selected_keyframe)
        self.keyframe_table.currentCellChanged.connect(lambda current_row, _current_col, _prev_row, _prev_col: self._on_keyframe_selection_changed())
        self.keyframe_table.currentCellChanged.connect(lambda current_row, _current_col, _prev_row, _prev_col: self._update_keyframe_preview_panels())
        self.tabs.currentChanged.connect(lambda _index: self._refresh_scene())
        self.preview.camera_changed.connect(self._apply_preview_camera)
        self.preview.light_position_changed.connect(self._apply_preview_light_position)
        self.preview.object_translation_changed.connect(self._apply_preview_object_translation)
        self.preview.object_scale_changed.connect(self._apply_preview_object_scale)
        self.preview.object_rotation_changed.connect(self._apply_preview_object_rotation)

        self.light_combo.currentIndexChanged.connect(self._on_light_selection_changed)
        self.light_enabled_checkbox.stateChanged.connect(self._on_light_editor_changed)
        self.light_color_button.color_changed.connect(lambda _color: self._on_light_editor_changed())
        self.light_x.valueChanged.connect(self._on_light_editor_changed)
        self.light_y.valueChanged.connect(self._on_light_editor_changed)
        self.light_z.valueChanged.connect(self._on_light_editor_changed)

        for widget in (
            self.base_camera_x,
            self.base_camera_y,
            self.base_camera_z,
            self.base_camera_distance,
            self.base_camera_elevation,
            self.base_camera_azimuth,
        ):
            widget.valueChanged.connect(self._sync_base_camera_from_controls)

        self._load_selected_light_into_editor()
        self._load_base_camera_into_editor()
        self._update_animation_mode_ui()
        self._update_stereo_window_ui()

    def _quality_scaled_shape(self, quality_percent: int) -> ShapeSettings:
        factor = max(0.05, quality_percent / 100.0)
        return ShapeSettings(
            shape=self.shape_combo.currentText(),
            fold_mode=self.fold_mode_combo.currentText(),
            fold_count=self.fold_count_spin.value(),
            size_x=self.size_x.value(),
            size_y=self.size_y.value(),
            size_z=self.size_z.value(),
            target_vertices=max(12, int(self.vertices_spin.value() * factor)),
            target_faces=max(12, int(self.faces_spin.value() * factor)),
            hollow=self.hollow_checkbox.isChecked(),
            color=self.color_button.color,
        )

    def _shape_settings_from_scene(self, scene: dict, quality_percent: int) -> ShapeSettings:
        factor = max(0.05, quality_percent / 100.0)
        shape = scene["shape"]
        material = scene["material"]
        return ShapeSettings(
            shape=shape["type"],
            fold_mode=shape.get("fold_mode", "None"),
            fold_count=int(shape.get("fold_count", 4)),
            size_x=float(shape["size_x"]),
            size_y=float(shape["size_y"]),
            size_z=float(shape["size_z"]),
            target_vertices=max(12, int(round(float(shape["vertices"]) * factor))),
            target_faces=max(12, int(round(float(shape["faces"]) * factor))),
            hollow=bool(material["hollow"]),
            color=tuple(int(channel) for channel in material["color"]),
        )
    def _transform_settings_from_scene(self, scene: dict) -> TransformSettings:
        transform = scene["transform"]
        return TransformSettings(
            scale=(float(transform["scale_x"]), float(transform["scale_y"]), float(transform["scale_z"])),
            rotation_deg=(float(transform["rotate_x"]), float(transform["rotate_y"]), float(transform["rotate_z"])),
            translation=(float(transform["add_x"]), float(transform["add_y"]), float(transform["add_z"])),
            iterations=max(1, int(round(float(transform["iterations"])))),
        )

    def _preview_settings_from_scene(self, scene: dict) -> PreviewSettings:
        camera = scene["camera"]
        material = scene["material"]
        view = scene["view"]
        return PreviewSettings(
            view_mode=view["mode"],
            color=tuple(int(channel) for channel in material["color"]),
            gradient_enabled=bool(material.get("gradient_enabled", False)),
            gradient_left=tuple(int(channel) for channel in material.get("gradient_left", material["color"])),
            gradient_mid=tuple(int(channel) for channel in material.get("gradient_mid", material["color"])),
            gradient_right=tuple(int(channel) for channel in material.get("gradient_right", material["color"])),
            gradient_speed=float(material.get("gradient_speed", 1.0)),
            iteration_count=max(1, int(round(float(scene["transform"]["iterations"])))),
            background_color=tuple(int(channel) for channel in view.get("background_color", [17, 19, 23])),
            hollow=bool(material["hollow"]),
            eye_separation=float(view["eye_separation"]),
            stereo_window=float(view.get("stereo_window", 0.0)),
            stereo_border_enabled=bool(view.get("stereo_border_enabled", False)),
            stereo_border_thickness=float(view.get("stereo_border_thickness", 1.0)),
            stereo_outline_enabled=bool(view.get("stereo_outline_enabled", False)),
            stereo_outline_thickness=float(view.get("stereo_outline_thickness", 0.5)),
            stereo_crop_enabled=bool(view.get("stereo_crop_enabled", True)),
            alpha=float(material["alpha"]) / 100.0,
            wire_thickness=float(material["wire_thickness"]),
            camera_center=(float(camera["center_x"]), float(camera["center_y"]), float(camera["center_z"])),
            camera_distance=float(camera["distance"]),
            camera_elevation=float(camera["elevation"]),
            camera_azimuth=float(camera["azimuth"]),
            camera_fov=float(camera["fov"]),
            show_floor=bool(view["show_floor"]),
            ambient_strength=float(material["ambient"]),
            diffuse_strength=float(material["diffuse"]),
            light_colors=tuple(tuple(int(channel) for channel in light["color"]) for light in material["lights"]),
            light_positions=tuple(tuple(float(value) for value in light["position"]) for light in material["lights"]),
            light_enabled=tuple(bool(light["enabled"]) for light in material["lights"]),
            active_light_index=self._selected_light_index(),
            light_edit_mode=self._lights_tab_active(),
            gizmo_visible=self._animator_tab_active() and view["mode"] == "Mono",
            gizmo_translation=(
                float(scene["transform"]["add_x"]),
                float(scene["transform"]["add_y"]),
                float(scene["transform"]["add_z"]),
            ),
            gizmo_scale=(
                float(scene["transform"]["scale_x"]),
                float(scene["transform"]["scale_y"]),
                float(scene["transform"]["scale_z"]),
            ),
            gizmo_rotation=(
                float(scene["transform"]["rotate_x"]),
                float(scene["transform"]["rotate_y"]),
                float(scene["transform"]["rotate_z"]),
            ),
        )

    def _apply_preview_size(self) -> None:
        mode = self._scene_config_for_frame().get("view", {}).get("mode", self.view_mode.currentText())
        self.preview.set_preview_resolution(QtCore.QSize(self.preview_width.value(), self.preview_height.value()), mode)
        self._sync_preview_widget_geometry()

    def _update_preview_snapshot(self, scene: dict) -> None:
        mode = scene.get("view", {}).get("mode", self.view_mode.currentText())
        image = self._render_scene_image(
            scene,
            QtCore.QSize(self.preview_width.value(), self.preview_height.value()),
            self.preview_quality.value(),
            mode_override=mode,
        )
        label_size = self.preview_image_label.size()
        if label_size.width() <= 0 or label_size.height() <= 0:
            return
        canvas = QtGui.QPixmap(label_size)
        canvas.fill(QtGui.QColor("#050607"))
        pixmap = QtGui.QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            QtCore.QSize(max(1, label_size.width() - 2), max(1, label_size.height() - 2)),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        painter = QtGui.QPainter(canvas)
        x = max(0, (label_size.width() - scaled.width()) // 2)
        y = max(0, (label_size.height() - scaled.height()) // 2)
        painter.drawPixmap(x, y, scaled)
        painter.end()
        self.preview_image_label.setPixmap(canvas)

    def _refresh_scene(self) -> None:
        try:
            self._apply_preview_size()
            scene = self._scene_config_for_frame()
            vertices, faces = build_ifs_geometry(self._shape_settings_from_scene(scene, self.preview_quality.value()), self._transform_settings_from_scene(scene))
            self._suppress_preview_camera_sync = True
            self.preview.update_mesh(vertices, faces, self._preview_settings_from_scene(scene))
            self._suppress_preview_camera_sync = False
            self._stereo_adjust_scene = json.loads(json.dumps(scene))
            self._stereo_adjust_vertices = np.asarray(vertices, dtype=np.float32)
            self._stereo_adjust_faces = np.asarray(faces, dtype=np.int32)
            self._update_preview_snapshot(scene)
            self.frame_label.setText(f"Current Frame: {self.frame_slider.value()}")
            self.status_label.setText(f"Vertices: {len(vertices):,}  Faces: {len(faces):,}")
        except Exception as exc:
            self._suppress_preview_camera_sync = False
            self.status_label.setText(f"Preview error: {exc}")

    def _render_scene_image(
        self,
        scene: dict,
        per_eye_size: QtCore.QSize,
        quality_percent: int,
        mode_override: str | None = None,
        stereo_window_override: float | None = None,
        stereo_border_enabled_override: bool | None = None,
        stereo_border_thickness_override: float | None = None,
        stereo_outline_enabled_override: bool | None = None,
        stereo_outline_thickness_override: float | None = None,
        transparent_background: bool = False,
    ) -> QtGui.QImage:
        scene_copy = json.loads(json.dumps(scene))
        if mode_override is not None:
            scene_copy["view"]["mode"] = mode_override
        if stereo_window_override is not None:
            scene_copy["view"]["stereo_window"] = float(stereo_window_override)
        if stereo_border_enabled_override is not None:
            scene_copy["view"]["stereo_border_enabled"] = bool(stereo_border_enabled_override)
        if stereo_border_thickness_override is not None:
            scene_copy["view"]["stereo_border_thickness"] = float(stereo_border_thickness_override)
        if stereo_outline_enabled_override is not None:
            scene_copy["view"]["stereo_outline_enabled"] = bool(stereo_outline_enabled_override)
        if stereo_outline_thickness_override is not None:
            scene_copy["view"]["stereo_outline_thickness"] = float(stereo_outline_thickness_override)
        vertices, faces = build_ifs_geometry(
            self._shape_settings_from_scene(scene_copy, quality_percent),
            self._transform_settings_from_scene(scene_copy),
        )
        self._offscreen_preview.update_mesh(vertices, faces, self._preview_settings_from_scene(scene_copy), refresh_visible=False)
        return self._offscreen_preview.render_to_image(
            per_eye_size,
            scene_copy["view"]["mode"],
            transparent_background=transparent_background,
        )

    def _sync_frame_bounds(self) -> None:
        total_frames = self._keyframe_total_frames() if self._keyframes else self.frames_spin.value()
        self.frame_slider.setRange(0, max(0, total_frames - 1))
        self.keyframe_frame_spin.setRange(1, max(1, total_frames))
        if self._keyframes:
            self.frames_spin.blockSignals(True)
            self.frames_spin.setValue(total_frames)
            self.frames_spin.blockSignals(False)
        if self.frame_slider.value() > self.frame_slider.maximum():
            self.frame_slider.setValue(self.frame_slider.maximum())
        self._refresh_scene()

    def _save_history_snapshot(self, reason: str) -> Path | None:
        try:
            self._history_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_reason = "".join(char.lower() if char.isalnum() else "_" for char in reason).strip("_") or "snapshot"
            path = self._history_dir / f"{timestamp}_{safe_reason}.json"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(self._collect_config(), handle, indent=2)

            snapshots = sorted(self._history_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
            for old_snapshot in snapshots[50:]:
                try:
                    old_snapshot.unlink()
                except OSError:
                    pass
            return path
        except OSError:
            return None

    def _play(self) -> None:
        if not self._timer.isActive():
            snapshot = self._save_history_snapshot("play")
            if snapshot is not None:
                self.statusBar().showMessage(f"History snapshot saved to {snapshot.name}", 3000)
        self._timer.start(int(1000 / self.fps_spin.value()))

    def _stop(self) -> None:
        self._timer.stop()

    def _advance_frame(self) -> None:
        maximum = self.frame_slider.maximum()
        next_frame = 0 if self.frame_slider.value() >= maximum else self.frame_slider.value() + 1
        self.frame_slider.setValue(next_frame)

    def _render_frame_image(self, frame: int, per_eye_size: QtCore.QSize, quality_percent: int, transparent_background: bool = False) -> QtGui.QImage:
        scene = self._scene_config_for_frame(frame)
        return self._render_scene_image(
            scene,
            per_eye_size,
            quality_percent,
            mode_override=scene.get("view", {}).get("mode", self.view_mode.currentText()),
            transparent_background=transparent_background,
        )

    def _render_current_frame_image(self, frame: int) -> QtGui.QImage:
        return self._render_frame_image(
            frame,
            QtCore.QSize(self.preview_width.value(), self.preview_height.value()),
            self.preview_quality.value(),
        )

    def _render_final_frame_image(self, frame: int) -> QtGui.QImage:
        return self._render_frame_image(
            frame,
            QtCore.QSize(self.render_width.value(), self.render_height.value()),
            self.render_quality.value(),
            transparent_background=self.transparent_export_checkbox.isChecked(),
        )

    def _render_stereo_adjustment_preview(
        self,
        mode: str,
        stereo_window: float,
        border_enabled: bool,
        border_thickness: float,
        outline_enabled: bool,
        outline_thickness: float,
        crop_enabled: bool,
    ) -> QtGui.QImage:
        scene = self._stereo_adjust_scene or self._scene_config_for_frame()
        scene_copy = json.loads(json.dumps(scene))
        scene_copy["view"]["mode"] = mode
        scene_copy["view"]["stereo_window"] = float(stereo_window)
        scene_copy["view"]["stereo_border_enabled"] = bool(border_enabled)
        scene_copy["view"]["stereo_border_thickness"] = float(border_thickness)
        scene_copy["view"]["stereo_outline_enabled"] = bool(outline_enabled)
        scene_copy["view"]["stereo_outline_thickness"] = float(outline_thickness)
        scene_copy["view"]["stereo_crop_enabled"] = bool(crop_enabled)
        if self._stereo_adjust_scene is None or len(self._stereo_adjust_vertices) == 0 or len(self._stereo_adjust_faces) == 0:
            self._stereo_adjust_vertices, self._stereo_adjust_faces = build_ifs_geometry(
                self._shape_settings_from_scene(scene_copy, self.preview_quality.value()),
                self._transform_settings_from_scene(scene_copy),
            )
            self._stereo_adjust_scene = json.loads(json.dumps(scene))
        self._offscreen_preview.update_mesh(
            self._stereo_adjust_vertices,
            self._stereo_adjust_faces,
            self._preview_settings_from_scene(scene_copy),
            refresh_visible=False,
        )
        base_width = max(1, self.preview_width.value())
        base_height = max(1, self.preview_height.value())
        scale = min(360.0 / base_width, 360.0 / base_height)
        render_width = max(220, int(round(base_width * scale)))
        render_height = max(124, int(round(base_height * scale)))
        return self._offscreen_preview.render_to_image(
            QtCore.QSize(render_width, render_height),
            mode,
        )

    def _open_stereo_window_dialog(self) -> None:
        if not self._stereo_adjustable_mode():
            return
        dialog = StereoWindowDialog(
            self,
            self.view_mode.currentText(),
            self.stereo_window_spin.value(),
            self.stereo_border_checkbox.isChecked(),
            self.stereo_border_thickness_spin.value(),
            self.stereo_outline_checkbox.isChecked(),
            self.stereo_outline_thickness_spin.value(),
            self.stereo_crop_checkbox.isChecked(),
            self._render_stereo_adjustment_preview,
        )
        if dialog.exec() == int(QtWidgets.QDialog.DialogCode.Accepted):
            self.stereo_window_spin.setValue(dialog.stereo_window_value())
            self.stereo_border_checkbox.setChecked(dialog.border_enabled())
            self.stereo_border_thickness_spin.setValue(dialog.border_thickness())
            self.stereo_outline_checkbox.setChecked(dialog.outline_enabled())
            self.stereo_outline_thickness_spin.setValue(dialog.outline_thickness())
            self.stereo_crop_checkbox.setChecked(dialog.crop_enabled())

    def _render_png(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Render PNG", "ifs_render.png", "PNG Files (*.png)")
        if not path:
            return
        frame = self.frame_slider.value()
        image = self._render_final_frame_image(frame)
        image.save(path, "PNG")
        self._refresh_scene()
        self.statusBar().showMessage(f"Rendered image saved to {path}", 5000)

    def _open_render_settings_dialog(self) -> RenderJobSettings | None:
        dialog = RenderSettingsDialog(
            self,
            total_frames=self.frames_spin.value(),
            default_fps=self.fps_spin.value(),
            sequence_pattern=self._sequence_pattern,
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        settings = dialog.settings()
        self._sequence_pattern = settings.sequence_pattern
        return settings

    def _render_mp4(self) -> None:
        settings = self._open_render_settings_dialog()
        if settings is None:
            return
        if self.audio_file_edit.text().strip() and not self._ffmpeg_available():
            QtWidgets.QMessageBox.warning(
                self,
                "ffmpeg Not Found",
                "ffmpeg was not found in PATH. MP4 audio muxing is unavailable, so the video will render without audio.",
            )
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Render MP4", "ifs_animation.mp4", "MP4 Files (*.mp4)")
        if not path:
            return

        writer = imageio.get_writer(path, fps=settings.fps, codec=settings.codec, format="FFMPEG", macro_block_size=1)
        try:
            completed = self._run_render_loop(
                title="Rendering MP4",
                on_frame=lambda frame, image: writer.append_data(self._qimage_to_numpy(image)),
                start_frame=settings.start_frame,
                end_frame=settings.end_frame,
            )
        finally:
            writer.close()
        if completed:
            self._mux_audio_into_mp4(path)
            self.statusBar().showMessage(f"Animation rendered to {path}", 5000)

    def _render_image_sequence(self) -> None:
        settings = self._open_render_settings_dialog()
        if settings is None:
            return
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if not directory:
            return

        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        def save_frame(frame: int, image: QtGui.QImage) -> None:
            filename = settings.sequence_pattern.format(frame=frame)
            image.save(str(output_dir / filename), "PNG")

        completed = self._run_render_loop(
            title="Rendering Image Sequence",
            on_frame=save_frame,
            start_frame=settings.start_frame,
            end_frame=settings.end_frame,
        )
        if completed:
            self.statusBar().showMessage(f"Image sequence rendered to {output_dir}", 5000)

    def _run_render_loop(self, title: str, on_frame, start_frame: int = 0, end_frame: int | None = None) -> bool:
        original_frame = self.frame_slider.value()
        last_frame = self.frames_spin.value() - 1 if end_frame is None else min(end_frame, self.frames_spin.value() - 1)
        first_frame = max(0, min(start_frame, last_frame))
        frame_count = max(0, last_frame - first_frame + 1)
        progress = QtWidgets.QProgressDialog(title, "Cancel", 0, frame_count, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()

        cancelled = False
        try:
            for index, frame in enumerate(range(first_frame, last_frame + 1), start=1):
                if progress.wasCanceled():
                    cancelled = True
                    break
                progress.setValue(index - 1)
                progress.setLabelText(f"{title}: frame {frame + 1} / {last_frame + 1}")
                self.frame_slider.setValue(frame)
                image = self._render_final_frame_image(frame)
                on_frame(frame, image)
                QtWidgets.QApplication.processEvents()
        finally:
            progress.setValue(frame_count)
            self.frame_slider.setValue(original_frame)
            self._refresh_scene()

        if cancelled:
            self.statusBar().showMessage(f"{title} cancelled", 5000)
        return not cancelled

    def _save_config(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Config", "ifs_config.json", "JSON Files (*.json)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self._collect_config(), handle, indent=2)
        self._remember_recent_file(path)
        self.statusBar().showMessage(f"Configuration saved to {path}", 5000)

    def _load_config(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load Config", "", "JSON Files (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                config = self._normalize_project_config(json.load(handle))
        except (OSError, json.JSONDecodeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Load Config", f"Could not load project JSON.\n\n{exc}")
            return
        self._apply_config(config)
        self._remember_recent_file(path)
        schema_version = config.get("project", {}).get("schema_version", self.PROJECT_SCHEMA_VERSION)
        self.statusBar().showMessage(f"Configuration loaded from {path} (schema v{schema_version})", 5000)

    def _open_recent_config(self) -> None:
        path = self.recent_files_combo.currentData()
        if not isinstance(path, str) or not path:
            return
        if not Path(path).exists():
            self._recent_files = [item for item in self._recent_files if item != path]
            self._save_recent_files()
            self._refresh_recent_files_ui()
            QtWidgets.QMessageBox.warning(self, "Open Recent", "That project file no longer exists.")
            return
        try:
            with open(path, "r", encoding="utf-8") as handle:
                config = self._normalize_project_config(json.load(handle))
        except (OSError, json.JSONDecodeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Open Recent", f"Could not load recent project.\n\n{exc}")
            return
        self._apply_config(config)
        self._remember_recent_file(path)
        self.statusBar().showMessage(f"Recent project loaded from {path}", 5000)

    def _load_starter_project(self) -> None:
        name = self.starter_project_combo.currentText()
        self._apply_config(self._starter_project_config(name))
        self.statusBar().showMessage(f"Starter project loaded: {name}", 5000)

    def _load_autosave_or_defaults(self) -> None:
        self._apply_config(self._normalize_project_config(self._default_project_config()))

    def _save_autosave(self) -> None:
        return

    def _reset_camera(self) -> None:
        fixed_camera = self._fixed_camera_config()
        self._restoring_camera = True
        self.camera_x.setValue(float(fixed_camera["center_x"]))
        self.camera_y.setValue(float(fixed_camera["center_y"]))
        self.camera_z.setValue(float(fixed_camera["center_z"]))
        self.camera_distance.setValue(float(fixed_camera["distance"]))
        self.camera_elevation.setValue(float(fixed_camera["elevation"]))
        self.camera_azimuth.setValue(float(fixed_camera["azimuth"]))
        self.camera_zoom_delta.setValue(0.0)
        self.camera_pitch_delta.setValue(0.0)
        self.camera_yaw_turns.setValue(0.0)
        self._camera_fov = float(fixed_camera["fov"])
        self._restoring_camera = False

        index = self._selected_keyframe_index()
        if index is not None and 0 <= index < len(self._keyframes):
            self._keyframes[index]["config"]["camera_motion"] = {
                "zoom_delta": 0.0,
                "pitch_delta": 0.0,
                "yaw_turns": 0.0,
            }
            self._refresh_keyframe_list()
            self.keyframe_table.selectRow(index)

        self.preview.set_camera(
            {
                "center": (fixed_camera["center_x"], fixed_camera["center_y"], fixed_camera["center_z"]),
                "distance": fixed_camera["distance"],
                "elevation": fixed_camera["elevation"],
                "azimuth": fixed_camera["azimuth"],
                "fov": fixed_camera["fov"],
            }
        )
        self._refresh_scene()
        self.statusBar().showMessage("Camera reset to default view", 4000)

    def _reset_project(self) -> None:
        self._timer.stop()
        self._apply_config(self._default_project_config())
        self.statusBar().showMessage("Project reset to a fresh default setup", 5000)

    def _update_alpha_label(self) -> None:
        self.alpha_value.setText(f"{self.alpha_slider.value() / 100.0:.2f}")

    def _apply_preview_camera(self, camera: dict) -> None:
        return

    def _apply_preview_light_position(self, index: int, position: tuple[float, float, float]) -> None:
        if not 0 <= index < len(self._light_data):
            return
        self._light_data[index]["position"] = tuple(float(value) for value in position)
        if index == self._selected_light_index():
            self._light_editor_guard = True
            self.light_x.setValue(position[0])
            self.light_y.setValue(position[1])
            self.light_z.setValue(position[2])
            self._light_editor_guard = False
        self._refresh_scene()

    def _apply_preview_object_translation(self, position: tuple[float, float, float]) -> None:
        if not self._animator_tab_active():
            return
        row = self._selected_table_row()
        if row is None:
            return
        values = [float(position[0]), float(position[1]), float(position[2])]
        for widget, value in zip((self.add_x, self.add_y, self.add_z), values):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self._sync_selected_keyframe_from_controls()
        self._refresh_scene()

    def _apply_preview_object_scale(self, scale: tuple[float, float, float]) -> None:
        if not self._animator_tab_active():
            return
        row = self._selected_table_row()
        if row is None:
            return
        values = [float(scale[0]), float(scale[1]), float(scale[2])]
        for widget, value in zip((self.scale_x, self.scale_y, self.scale_z), values):
            widget.blockSignals(True)
            widget.setValue(max(widget.minimum(), min(widget.maximum(), value)))
            widget.blockSignals(False)
        self._sync_selected_keyframe_from_controls()
        self._refresh_scene()

    def _apply_preview_object_rotation(self, rotation: tuple[float, float, float]) -> None:
        if not self._animator_tab_active():
            return
        row = self._selected_table_row()
        if row is None:
            return
        values = [float(rotation[0]), float(rotation[1]), float(rotation[2])]
        for widget, value in zip((self.rotate_x, self.rotate_y, self.rotate_z), values):
            widget.blockSignals(True)
            widget.setValue(max(widget.minimum(), min(widget.maximum(), value)))
            widget.blockSignals(False)
        self._sync_selected_keyframe_from_controls()
        self._refresh_scene()

    def _collect_config(self) -> dict:
        camera = self.preview.current_camera()
        return {
            "project": {
                "app": "IFS Animator",
                "schema_version": self.PROJECT_SCHEMA_VERSION,
            },
            "shape": {
                "type": self.shape_combo.currentText(),
                "fold_mode": self.fold_mode_combo.currentText(),
                "fold_count": self.fold_count_spin.value(),
                "size_x": self.size_x.value(),
                "size_y": self.size_y.value(),
                "size_z": self.size_z.value(),
                "vertices": self.vertices_spin.value(),
                "faces": self.faces_spin.value(),
            },
            "material": {
                "hollow": self.hollow_checkbox.isChecked(),
                "wire_thickness": self.wire_thickness.value(),
                "alpha": self.alpha_slider.value(),
                "color": list(self.color_button.color),
                "gradient_enabled": self.gradient_enabled_checkbox.isChecked(),
                "gradient_left": list(self.gradient_left_button.color),
                "gradient_mid": list(self.gradient_mid_button.color),
                "gradient_right": list(self.gradient_right_button.color),
                "gradient_speed": self.gradient_speed.value(),
                "ambient": self.ambient_spin.value(),
                "diffuse": self.diffuse_spin.value(),
                "lights": [
                    {
                        "enabled": bool(light["enabled"]),
                        "color": list(light["color"]),
                        "position": [float(value) for value in light["position"]],
                    }
                    for light in self._light_data
                ],
            },
            "transform": {
                "scale_x": self.scale_x.value(),
                "scale_y": self.scale_y.value(),
                "scale_z": self.scale_z.value(),
                "rotate_x": self.rotate_x.value(),
                "rotate_y": self.rotate_y.value(),
                "rotate_z": self.rotate_z.value(),
                "add_x": self.add_x.value(),
                "add_y": self.add_y.value(),
                "add_z": self.add_z.value(),
                "iterations": self.iterations_spin.value(),
            },
            "animation": {
                "frames": self.frames_spin.value(),
                "current_frame": self.frame_slider.value(),
                "fps": self.fps_spin.value(),
            },
            "camera": {
                "center_x": self._base_segment_config.get("camera", {}).get("center_x", camera["center"][0]),
                "center_y": self._base_segment_config.get("camera", {}).get("center_y", camera["center"][1]),
                "center_z": self._base_segment_config.get("camera", {}).get("center_z", camera["center"][2]),
                "distance": self._base_segment_config.get("camera", {}).get("distance", camera["distance"]),
                "elevation": self._base_segment_config.get("camera", {}).get("elevation", camera["elevation"]),
                "azimuth": self._base_segment_config.get("camera", {}).get("azimuth", camera["azimuth"]),
                "fov": self._base_segment_config.get("camera", {}).get("fov", self._camera_fov),
            },
            "view": {
                "mode": self.view_mode.currentText(),
                "eye_separation": self.eye_separation.value(),
                "stereo_window": self.stereo_window_spin.value(),
                "stereo_border_enabled": self.stereo_border_checkbox.isChecked(),
                "stereo_border_thickness": self.stereo_border_thickness_spin.value(),
                "stereo_outline_enabled": self.stereo_outline_checkbox.isChecked(),
                "stereo_outline_thickness": self.stereo_outline_thickness_spin.value(),
                "stereo_crop_enabled": self.stereo_crop_checkbox.isChecked(),
                "background_color": list(self.background_color_button.color),
                "preview_quality": self.preview_quality.value(),
                "render_quality": self.render_quality.value(),
                "export_preset": self.export_preset_combo.currentText(),
                "preview_width": self.preview_width.value(),
                "preview_height": self.preview_height.value(),
                "render_width": self.render_width.value(),
                "render_height": self.render_height.value(),
                "transparent_export": self.transparent_export_checkbox.isChecked(),
                "show_floor": self.show_floor_checkbox.isChecked(),
                "audio_file": self.audio_file_edit.text().strip(),
                "sequence_pattern": self._sequence_pattern,
            },
            "keyframes": {
                "items": self._keyframes,
            },
        }

    def _apply_config(self, config: dict) -> None:
        config = self._normalize_project_config(config)
        shape = config.get("shape", {})
        material = config.get("material", {})
        transform = config.get("transform", {})
        animation = config.get("animation", {})
        camera = config.get("camera", {})
        view = config.get("view", {})
        keyframes = config.get("keyframes", {})

        self.shape_combo.setCurrentText(shape.get("type", self.shape_combo.currentText()))
        self.fold_mode_combo.setCurrentText(shape.get("fold_mode", self.fold_mode_combo.currentText()))
        self.fold_count_spin.setValue(int(shape.get("fold_count", self.fold_count_spin.value())))
        self.size_x.setValue(shape.get("size_x", self.size_x.value()))
        self.size_y.setValue(shape.get("size_y", self.size_y.value()))
        self.size_z.setValue(shape.get("size_z", self.size_z.value()))
        self.vertices_spin.setValue(shape.get("vertices", self.vertices_spin.value()))
        self.faces_spin.setValue(shape.get("faces", self.faces_spin.value()))

        self.hollow_checkbox.setChecked(material.get("hollow", self.hollow_checkbox.isChecked()))
        self.wire_thickness.setValue(material.get("wire_thickness", self.wire_thickness.value()))
        self.alpha_slider.setValue(int(material.get("alpha", self.alpha_slider.value())))
        self.ambient_spin.setValue(material.get("ambient", self.ambient_spin.value()))
        self.diffuse_spin.setValue(material.get("diffuse", self.diffuse_spin.value()))
        color = material.get("color")
        if isinstance(color, list) and len(color) == 3:
            self.color_button.set_color(tuple(int(channel) for channel in color))
        self.gradient_enabled_checkbox.setChecked(bool(material.get("gradient_enabled", self.gradient_enabled_checkbox.isChecked())))
        gradient_left = material.get("gradient_left")
        if isinstance(gradient_left, list) and len(gradient_left) == 3:
            self.gradient_left_button.set_color(tuple(int(channel) for channel in gradient_left))
        gradient_mid = material.get("gradient_mid")
        if isinstance(gradient_mid, list) and len(gradient_mid) == 3:
            self.gradient_mid_button.set_color(tuple(int(channel) for channel in gradient_mid))
        gradient_right = material.get("gradient_right")
        if isinstance(gradient_right, list) and len(gradient_right) == 3:
            self.gradient_right_button.set_color(tuple(int(channel) for channel in gradient_right))
        self.gradient_speed.setValue(float(material.get("gradient_speed", self.gradient_speed.value())))
        self.material_preset_combo.setCurrentText(material.get("preset", self.material_preset_combo.currentText()))

        loaded_lights = material.get("lights")
        if isinstance(loaded_lights, list) and len(loaded_lights) == 4:
            updated_lights = []
            for fallback, light in zip(self._light_data, loaded_lights):
                updated_lights.append(
                    {
                        "enabled": bool(light.get("enabled", fallback["enabled"])),
                        "color": tuple(int(channel) for channel in light.get("color", fallback["color"])),
                        "position": tuple(float(value) for value in light.get("position", fallback["position"])),
                    }
                )
            self._light_data = updated_lights
        else:
            legacy_keys = []
            for index, fallback in enumerate(self._light_data, start=1):
                legacy_color = material.get(f"light_{index}")
                legacy_position = material.get(f"light_{index}_pos")
                legacy_keys.append(
                    {
                        "enabled": True,
                        "color": tuple(int(channel) for channel in legacy_color) if isinstance(legacy_color, list) and len(legacy_color) == 3 else fallback["color"],
                        "position": tuple(float(value) for value in legacy_position) if isinstance(legacy_position, list) and len(legacy_position) == 3 else fallback["position"],
                    }
                )
            self._light_data = legacy_keys
        self._load_selected_light_into_editor()

        self.scale_x.setValue(transform.get("scale_x", self.scale_x.value()))
        self.scale_y.setValue(transform.get("scale_y", self.scale_y.value()))
        self.scale_z.setValue(transform.get("scale_z", self.scale_z.value()))
        self.rotate_x.setValue(transform.get("rotate_x", self.rotate_x.value()))
        self.rotate_y.setValue(transform.get("rotate_y", self.rotate_y.value()))
        self.rotate_z.setValue(transform.get("rotate_z", self.rotate_z.value()))
        self.add_x.setValue(transform.get("add_x", self.add_x.value()))
        self.add_y.setValue(transform.get("add_y", self.add_y.value()))
        self.add_z.setValue(transform.get("add_z", self.add_z.value()))
        self.iterations_spin.setValue(transform.get("iterations", self.iterations_spin.value()))

        self.frames_spin.setValue(animation.get("frames", self.frames_spin.value()))
        self.fps_spin.setValue(animation.get("fps", self.fps_spin.value()))

        self.view_mode.setCurrentText(view.get("mode", self.view_mode.currentText()))
        self.eye_separation.setValue(view.get("eye_separation", self.eye_separation.value()))
        self.stereo_window_spin.setValue(float(view.get("stereo_window", self.stereo_window_spin.value())))
        self.stereo_border_checkbox.setChecked(bool(view.get("stereo_border_enabled", self.stereo_border_checkbox.isChecked())))
        self.stereo_border_thickness_spin.setValue(float(view.get("stereo_border_thickness", self.stereo_border_thickness_spin.value())))
        self.stereo_outline_checkbox.setChecked(bool(view.get("stereo_outline_enabled", self.stereo_outline_checkbox.isChecked())))
        self.stereo_outline_thickness_spin.setValue(float(view.get("stereo_outline_thickness", self.stereo_outline_thickness_spin.value())))
        self.stereo_crop_checkbox.setChecked(bool(view.get("stereo_crop_enabled", self.stereo_crop_checkbox.isChecked())))
        background_color = view.get("background_color")
        if isinstance(background_color, list) and len(background_color) == 3:
            self.background_color_button.set_color(tuple(int(channel) for channel in background_color))
        self.audio_file_edit.setText(view.get("audio_file", self.audio_file_edit.text()))
        self.preview_quality.setValue(view.get("preview_quality", self.preview_quality.value()))
        self.render_quality.setValue(view.get("render_quality", self.render_quality.value()))
        self.export_preset_combo.setCurrentText(view.get("export_preset", self.export_preset_combo.currentText()))
        self.preview_width.setValue(view.get("preview_width", self.preview_width.value()))
        self.preview_height.setValue(view.get("preview_height", self.preview_height.value()))
        self.render_width.setValue(view.get("render_width", self.render_width.value()))
        self.render_height.setValue(view.get("render_height", self.render_height.value()))
        self.transparent_export_checkbox.setChecked(bool(view.get("transparent_export", self.transparent_export_checkbox.isChecked())))
        self.show_floor_checkbox.setChecked(view.get("show_floor", self.show_floor_checkbox.isChecked()))
        self._sequence_pattern = view.get("sequence_pattern", self._sequence_pattern)
        self._base_segment_config = {
            "transform": {
                "scale_x": float(transform.get("scale_x", self.scale_x.value())),
                "scale_y": float(transform.get("scale_y", self.scale_y.value())),
                "scale_z": float(transform.get("scale_z", self.scale_z.value())),
                "rotate_x": float(transform.get("rotate_x", self.rotate_x.value())),
                "rotate_y": float(transform.get("rotate_y", self.rotate_y.value())),
                "rotate_z": float(transform.get("rotate_z", self.rotate_z.value())),
                "add_x": float(transform.get("add_x", self.add_x.value())),
                "add_y": float(transform.get("add_y", self.add_y.value())),
                "add_z": float(transform.get("add_z", self.add_z.value())),
                "iterations": int(transform.get("iterations", self.iterations_spin.value())),
            },
            "camera": {
                "center_x": float(camera.get("center_x", self.camera_x.value())),
                "center_y": float(camera.get("center_y", self.camera_y.value())),
                "center_z": float(camera.get("center_z", self.camera_z.value())),
                "distance": float(camera.get("distance", self.camera_distance.value())),
                "elevation": float(camera.get("elevation", self.camera_elevation.value())),
                "azimuth": float(camera.get("azimuth", self.camera_azimuth.value())),
                "fov": float(camera.get("fov", self._camera_fov)),
            },
            "camera_motion": {
                "zoom_delta": 0.0,
                "pitch_delta": 0.0,
                "yaw_turns": 0.0,
            },
        }
        items = keyframes.get("items", [])
        if isinstance(items, list):
            self._keyframes = [
                {
                    "duration": max(0.05, float(item.get("duration", item.get("frame", 1.0)))),
                    "easing": item.get("easing", "Linear"),
                    "config": {
                        **item.get("config", self._keyframe_state_from_widgets()),
                        "camera_motion": item.get("config", {}).get("camera_motion", {"zoom_delta": 0.0, "pitch_delta": 0.0, "yaw_turns": 0.0}),
                    },
                }
                for item in items
            ]
        else:
            self._keyframes = []
        if not self._keyframes:
            self._keyframes = [{"duration": 1.0, "easing": "Linear", "config": self._keyframe_state_from_widgets()}]
        if len(self._keyframes) == 1:
            only = self._keyframes[0].get("config", {})
            default_base = self._default_project_config()["keyframes"]["items"][0]["config"]
            if (
                only.get("transform", {}) == self._base_segment_config.get("transform", {})
                and only.get("camera", {}) == self._base_segment_config.get("camera", {})
                and only.get("camera_motion", {"zoom_delta": 0.0, "pitch_delta": 0.0, "yaw_turns": 0.0}) == {"zoom_delta": 0.0, "pitch_delta": 0.0, "yaw_turns": 0.0}
            ):
                self._base_segment_config = {
                    "transform": dict(default_base["transform"]),
                    "camera": dict(default_base["camera"]),
                    "camera_motion": dict(default_base.get("camera_motion", {"zoom_delta": 0.0, "pitch_delta": 0.0, "yaw_turns": 0.0})),
                }
        self._refresh_keyframe_list()
        self._update_animation_mode_ui()
        if self._keyframes:
            self.keyframe_table.selectRow(0)

        self._restoring_camera = True
        self.camera_x.setValue(camera.get("center_x", self.camera_x.value()))
        self.camera_y.setValue(camera.get("center_y", self.camera_y.value()))
        self.camera_z.setValue(camera.get("center_z", self.camera_z.value()))
        self.camera_distance.setValue(camera.get("distance", self.camera_distance.value()))
        self.camera_elevation.setValue(camera.get("elevation", self.camera_elevation.value()))
        self.camera_azimuth.setValue(camera.get("azimuth", self.camera_azimuth.value()))
        self._camera_fov = float(camera.get("fov", self._camera_fov))
        self._restoring_camera = False

        self._update_alpha_label()
        self._apply_preview_size()
        self._sync_frame_bounds()
        self.frame_slider.setValue(min(animation.get("current_frame", self.frame_slider.value()), self.frame_slider.maximum()))
        self.preview.set_camera(
            {
                "center": (self.camera_x.value(), self.camera_y.value(), self.camera_z.value()),
                "distance": self.camera_distance.value(),
                "elevation": self.camera_elevation.value(),
                "azimuth": self.camera_azimuth.value(),
                "fov": self._camera_fov,
            }
        )
        self._refresh_scene()
    def _qimage_to_numpy(self, image: QtGui.QImage) -> np.ndarray:
        converted = image.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
        width = converted.width()
        height = converted.height()
        buffer = converted.bits()
        array = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
        return array[:, :, :3].copy()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        super().closeEvent(event)

    @staticmethod
    def _double_spin(value: float, minimum: float, maximum: float, step: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setSingleStep(step)
        step_text = f"{step:.6f}".rstrip("0")
        decimals = len(step_text.split(".")[1]) if "." in step_text else 0
        spin.setDecimals(max(1, min(3, decimals)))
        return spin


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    english_locale = QtCore.QLocale(QtCore.QLocale.Language.English, QtCore.QLocale.Country.UnitedStates)
    QtCore.QLocale.setDefault(english_locale)
    app.setLayoutDirection(QtCore.Qt.LayoutDirection.LeftToRight)
    app.setStyle("Fusion")
    icon_path = Path(__file__).resolve().with_name("assets") / "app_icon.png"
    if icon_path.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon_path)))
    window = MainWindow()
    window.setLocale(english_locale)
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())














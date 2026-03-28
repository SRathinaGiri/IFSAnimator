from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


@dataclass(frozen=True)
class PreviewSettings:
    view_mode: str
    color: tuple[int, int, int]
    gradient_enabled: bool
    gradient_left: tuple[int, int, int]
    gradient_mid: tuple[int, int, int]
    gradient_right: tuple[int, int, int]
    gradient_speed: float
    iteration_count: int
    background_color: tuple[int, int, int]
    hollow: bool
    eye_separation: float
    stereo_window: float
    stereo_border_enabled: bool
    stereo_border_thickness: float
    stereo_outline_enabled: bool
    stereo_outline_thickness: float
    stereo_crop_enabled: bool
    alpha: float
    wire_thickness: float
    camera_center: tuple[float, float, float]
    camera_distance: float
    camera_elevation: float
    camera_azimuth: float
    camera_fov: float
    show_floor: bool
    ambient_strength: float
    diffuse_strength: float
    light_colors: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]
    light_positions: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    light_enabled: tuple[bool, bool, bool, bool]
    active_light_index: int
    light_edit_mode: bool
    gizmo_visible: bool
    gizmo_translation: tuple[float, float, float]
    gizmo_scale: tuple[float, float, float]
    gizmo_rotation: tuple[float, float, float]


class StereoPreviewWidget(QtWidgets.QWidget):
    camera_changed = QtCore.Signal(dict)
    light_position_changed = QtCore.Signal(int, tuple)
    object_translation_changed = QtCore.Signal(tuple)
    object_scale_changed = QtCore.Signal(tuple)
    object_rotation_changed = QtCore.Signal(tuple)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._image_label = QtWidgets.QLabel(self)
        self._image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._image_label.setStyleSheet("background-color: #111317;")
        self._image_label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._preview_total_size = QtCore.QSize(960, 540)
        self._current_vertices = np.zeros((0, 3), dtype=np.float32)
        self._current_faces = np.zeros((0, 3), dtype=np.int32)
        self._current_settings: PreviewSettings | None = None
        self._current_camera = {
            "distance": 12.0,
            "elevation": 20.0,
            "azimuth": 35.0,
            "fov": 60.0,
            "center": (0.0, 0.0, 0.0),
        }
        self._drag_axis: str | None = None
        self._drag_kind: str | None = None
        self._drag_start_mouse = QtCore.QPointF()
        self._drag_start_translation = np.zeros(3, dtype=float)
        self._drag_start_scale = np.ones(3, dtype=float)
        self._drag_start_rotation = np.zeros(3, dtype=float)
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self._update_image_geometry()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_image_geometry()
        self._refresh_visible_views()

    def _update_image_geometry(self) -> None:
        total_width = max(1, self._preview_total_size.width())
        total_height = max(1, self._preview_total_size.height())
        available_width = max(1, self.width())
        available_height = max(1, self.height())
        scale = min(available_width / total_width, available_height / total_height)
        scaled_width = max(1, int(total_width * scale))
        scaled_height = max(1, int(total_height * scale))
        x = (available_width - scaled_width) // 2
        y = (available_height - scaled_height) // 2
        self._image_label.setGeometry(x, y, scaled_width, scaled_height)

    def _refresh_visible_views(self) -> None:
        image = self.snapshot_image()
        if image.isNull():
            self._image_label.clear()
            return
        pixmap = QtGui.QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            self._image_label.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        self._image_label.setPixmap(scaled)

    def set_preview_resolution(self, per_eye_size: QtCore.QSize, view_mode: str) -> None:
        self._preview_total_size = self.actual_size_for_mode(per_eye_size, view_mode)
        self._update_image_geometry()
        self._refresh_visible_views()

    def actual_size_for_mode(self, per_eye_size: QtCore.QSize, view_mode: str | None = None) -> QtCore.QSize:
        mode = view_mode or (self._current_settings.view_mode if self._current_settings else "Mono")
        if mode in {"Parallel View", "Cross View"}:
            return QtCore.QSize(per_eye_size.width() * 2, per_eye_size.height())
        return per_eye_size

    def set_floor_visible(self, visible: bool) -> None:
        return

    def set_camera(self, camera: dict) -> None:
        self._current_camera = {
            "center": tuple(float(v) for v in camera.get("center", (0.0, 0.0, 0.0))),
            "distance": float(camera.get("distance", 12.0)),
            "elevation": float(camera.get("elevation", 20.0)),
            "azimuth": float(camera.get("azimuth", 35.0)),
            "fov": float(camera.get("fov", 60.0)),
        }
        self._refresh_visible_views()

    def current_camera(self) -> dict:
        return dict(self._current_camera)

    def sync_stereo_from_left_view(self) -> dict:
        return dict(self._current_camera)

    def update_mesh(self, vertices: np.ndarray, faces: np.ndarray, settings: PreviewSettings, refresh_visible: bool = True) -> None:
        self._current_vertices = np.asarray(vertices, dtype=np.float32)
        self._current_faces = np.asarray(faces, dtype=np.int32)
        self._current_settings = settings
        self._image_label.setStyleSheet(
            "background-color: rgb({}, {}, {});".format(*settings.background_color)
        )
        self._current_camera = {
            "center": settings.camera_center,
            "distance": settings.camera_distance,
            "elevation": settings.camera_elevation,
            "azimuth": settings.camera_azimuth,
            "fov": settings.camera_fov,
        }
        if refresh_visible:
            self._refresh_visible_views()

    def snapshot_image(self, size: QtCore.QSize | None = None) -> QtGui.QImage:
        render_size = size or self._preview_total_size
        image = self.render_to_image(render_size)
        if size is None or image.isNull() or image.size() == size:
            return image
        return image.scaled(
            size,
            QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )

    def render_to_image(self, per_eye_size: QtCore.QSize, view_mode: str | None = None, transparent_background: bool = False) -> QtGui.QImage:
        mode = view_mode or (self._current_settings.view_mode if self._current_settings else "Mono")
        if mode in {"Parallel View", "Cross View"}:
            return self._render_stereo_pair(per_eye_size, mode, transparent_background=transparent_background)
        if mode == "Anaglyph":
            return self._render_anaglyph(per_eye_size, transparent_background=transparent_background)
        return self._render_single_software_view(self._current_camera, per_eye_size, transparent_background=transparent_background)

    def _blank_image(self, size: QtCore.QSize, transparent_background: bool = False) -> QtGui.QImage:
        image = QtGui.QImage(max(1, size.width()), max(1, size.height()), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        if transparent_background:
            image.fill(QtCore.Qt.GlobalColor.transparent)
            return image
        background = QtGui.QColor("#111317")
        if self._current_settings is not None:
            background = QtGui.QColor(*self._current_settings.background_color)
        image.fill(background)
        return image

    def _camera_basis(self, camera: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        center = np.asarray(camera["center"], dtype=float)
        elevation = np.radians(camera["elevation"])
        azimuth = np.radians(camera["azimuth"])
        eye = center + camera["distance"] * np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ],
            dtype=float,
        )
        forward = center - eye
        forward /= np.linalg.norm(forward) if np.linalg.norm(forward) > 1e-6 else 1.0
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=float)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        up /= np.linalg.norm(up) if np.linalg.norm(up) > 1e-6 else 1.0
        return eye, forward, right, up

    def _camera_with_eye_offset(self, eye_offset: float) -> dict:
        base = dict(self._current_camera)
        _, _, right, _ = self._camera_basis(base)
        center = np.asarray(base["center"], dtype=float) + right * eye_offset
        base["center"] = tuple(float(v) for v in center)
        return base

    def _project_vertices(
        self, vertices: np.ndarray, camera: dict, size: QtCore.QSize
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eye, forward, right, up = self._camera_basis(camera)
        relative = vertices.astype(float) - eye
        x_cam = relative @ right
        y_cam = relative @ up
        z_cam = relative @ forward
        height = max(1, size.height())
        width = max(1, size.width())
        fov = np.radians(max(1.0, float(camera.get("fov", 60.0))))
        focal = (height / 2.0) / max(np.tan(fov / 2.0), 1e-6)
        screen_x = width / 2.0 + (x_cam * focal / np.maximum(z_cam, 1e-6))
        screen_y = height / 2.0 - (y_cam * focal / np.maximum(z_cam, 1e-6))
        return np.column_stack((screen_x, screen_y)), z_cam, eye, forward

    def _draw_floor(self, painter: QtGui.QPainter, camera: dict, size: QtCore.QSize) -> None:
        settings = self._current_settings
        if settings is None or not settings.show_floor:
            return
        painter.setPen(QtGui.QPen(QtGui.QColor(72, 80, 92, 140), 1.0))
        for offset in range(-4, 5):
            segments = (
                np.asarray([[-4.0, float(offset), -2.5], [4.0, float(offset), -2.5]], dtype=float),
                np.asarray([[float(offset), -4.0, -2.5], [float(offset), 4.0, -2.5]], dtype=float),
            )
            for segment in segments:
                projected, depth, _, _ = self._project_vertices(segment, camera, size)
                if np.any(depth <= 0.01):
                    continue
                painter.drawLine(
                    QtCore.QPointF(float(projected[0, 0]), float(projected[0, 1])),
                    QtCore.QPointF(float(projected[1, 0]), float(projected[1, 1])),
                )

    def _draw_light_markers(self, painter: QtGui.QPainter, camera: dict, size: QtCore.QSize) -> None:
        settings = self._current_settings
        if settings is None:
            return
        positions = np.asarray(settings.light_positions, dtype=float)
        projected, depth, _, _ = self._project_vertices(positions, camera, size)
        active = int(np.clip(settings.active_light_index, 0, 3))
        for index, point_depth in enumerate(depth):
            if point_depth <= 0.01:
                continue
            color = settings.light_colors[index]
            enabled = settings.light_enabled[index]
            alpha = 240 if enabled else 80
            radius = 8 if index == active else 6
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 180 if index == active else 90), 1.0))
            painter.setBrush(QtGui.QBrush(QtGui.QColor(color[0], color[1], color[2], alpha)))
            painter.drawEllipse(QtCore.QPointF(float(projected[index, 0]), float(projected[index, 1])), radius, radius)

    def _gizmo_geometry(self, camera: dict, size: QtCore.QSize) -> dict[str, object] | None:
        settings = self._current_settings
        if settings is None or not settings.gizmo_visible:
            return None
        center = np.asarray(settings.gizmo_translation, dtype=float)
        axis_length = 1.2
        scale_length = 1.7
        rotation_offset = 0.95
        points = np.array(
            [
                center,
                center + np.array([axis_length, 0.0, 0.0], dtype=float),
                center + np.array([0.0, axis_length, 0.0], dtype=float),
                center + np.array([0.0, 0.0, axis_length], dtype=float),
                center + np.array([scale_length, 0.0, 0.0], dtype=float),
                center + np.array([0.0, scale_length, 0.0], dtype=float),
                center + np.array([0.0, 0.0, scale_length], dtype=float),
                center + np.array([0.0, rotation_offset, rotation_offset], dtype=float),
                center + np.array([rotation_offset, 0.0, rotation_offset], dtype=float),
                center + np.array([rotation_offset, rotation_offset, 0.0], dtype=float),
            ],
            dtype=float,
        )
        projected, depth, _, _ = self._project_vertices(points, camera, size)
        if np.any(depth <= 0.01):
            return None
        return {
            "center": projected[0],
            "translate": {"x": projected[1], "y": projected[2], "z": projected[3]},
            "scale": {"x": projected[4], "y": projected[5], "z": projected[6]},
            "rotate": {"x": projected[7], "y": projected[8], "z": projected[9]},
            "translate_length": axis_length,
        }

    def _draw_object_gizmo(self, painter: QtGui.QPainter, camera: dict, size: QtCore.QSize) -> None:
        geometry = self._gizmo_geometry(camera, size)
        if geometry is None:
            return
        center = geometry["center"]
        translate_axes = geometry["translate"]
        scale_axes = geometry["scale"]
        rotate_axes = geometry["rotate"]
        colors = {
            "x": QtGui.QColor(244, 74, 74, 230),
            "y": QtGui.QColor(92, 214, 92, 230),
            "z": QtGui.QColor(88, 156, 255, 230),
        }
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 180), 1.25))
        painter.drawEllipse(QtCore.QPointF(float(center[0]), float(center[1])), 4.0, 4.0)
        for axis_name, endpoint in translate_axes.items():
            painter.setPen(QtGui.QPen(colors[axis_name], 2.2))
            painter.drawLine(
                QtCore.QPointF(float(center[0]), float(center[1])),
                QtCore.QPointF(float(endpoint[0]), float(endpoint[1])),
            )
            painter.setBrush(QtGui.QBrush(colors[axis_name]))
            painter.drawEllipse(QtCore.QPointF(float(endpoint[0]), float(endpoint[1])), 6.0, 6.0)
        for axis_name, endpoint in scale_axes.items():
            painter.setPen(QtGui.QPen(colors[axis_name], 2.0, QtCore.Qt.PenStyle.DashLine))
            painter.drawLine(
                QtCore.QPointF(float(translate_axes[axis_name][0]), float(translate_axes[axis_name][1])),
                QtCore.QPointF(float(endpoint[0]), float(endpoint[1])),
            )
            painter.setBrush(QtGui.QBrush(colors[axis_name]))
            painter.drawRect(QtCore.QRectF(float(endpoint[0]) - 5.0, float(endpoint[1]) - 5.0, 10.0, 10.0))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        for axis_name, endpoint in rotate_axes.items():
            painter.setPen(QtGui.QPen(colors[axis_name], 2.0))
            painter.drawEllipse(QtCore.QPointF(float(endpoint[0]), float(endpoint[1])), 6.5, 6.5)

    def _map_widget_to_preview_point(self, pos: QtCore.QPointF) -> QtCore.QPointF | None:
        label_rect = self._image_label.geometry()
        if not label_rect.contains(int(pos.x()), int(pos.y())):
            return None
        x = (pos.x() - label_rect.x()) / max(1.0, float(label_rect.width()))
        y = (pos.y() - label_rect.y()) / max(1.0, float(label_rect.height()))
        return QtCore.QPointF(x * self._preview_total_size.width(), y * self._preview_total_size.height())

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        preview_pos = self._map_widget_to_preview_point(event.position())
        if preview_pos is None or self._current_settings is None or not self._current_settings.gizmo_visible:
            super().mousePressEvent(event)
            return
        geometry = self._gizmo_geometry(self._current_camera, self._preview_total_size)
        if geometry is None:
            super().mousePressEvent(event)
            return
        pointer = np.array([preview_pos.x(), preview_pos.y()], dtype=float)
        nearest_kind = None
        nearest_axis = None
        nearest_distance = 14.0
        for kind in ("translate", "scale", "rotate"):
            for axis_name, endpoint in geometry[kind].items():
                distance = float(np.linalg.norm(pointer - endpoint))
                threshold = 14.0 if kind != "rotate" else 16.0
                if distance < min(nearest_distance, threshold):
                    nearest_kind = kind
                    nearest_axis = axis_name
                    nearest_distance = distance
        if nearest_axis is not None and nearest_kind is not None:
            self._drag_kind = nearest_kind
            self._drag_axis = nearest_axis
            self._drag_start_mouse = preview_pos
            self._drag_start_translation = np.asarray(self._current_settings.gizmo_translation, dtype=float)
            self._drag_start_scale = np.asarray(self._current_settings.gizmo_scale, dtype=float)
            self._drag_start_rotation = np.asarray(self._current_settings.gizmo_rotation, dtype=float)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_axis is None or self._drag_kind is None or self._current_settings is None:
            super().mouseMoveEvent(event)
            return
        preview_pos = self._map_widget_to_preview_point(event.position())
        if preview_pos is None:
            super().mouseMoveEvent(event)
            return
        geometry = self._gizmo_geometry(self._current_camera, self._preview_total_size)
        if geometry is None:
            super().mouseMoveEvent(event)
            return
        center = geometry["center"]
        axis_points = geometry[self._drag_kind]
        endpoint = axis_points[self._drag_axis]
        axis_vector = endpoint - center
        axis_length_px = float(np.linalg.norm(axis_vector))
        if axis_length_px < 1e-6:
            super().mouseMoveEvent(event)
            return
        delta = np.array([preview_pos.x() - self._drag_start_mouse.x(), preview_pos.y() - self._drag_start_mouse.y()], dtype=float)
        axis_direction = axis_vector / axis_length_px
        projected_delta = float(np.dot(delta, axis_direction))
        axis_index = {"x": 0, "y": 1, "z": 2}[self._drag_axis]
        if self._drag_kind == "translate":
            world_delta = projected_delta * (float(geometry["translate_length"]) / axis_length_px)
            updated = self._drag_start_translation.copy()
            updated[axis_index] = self._drag_start_translation[axis_index] + world_delta
            self.object_translation_changed.emit(tuple(float(value) for value in updated))
        elif self._drag_kind == "scale":
            updated = self._drag_start_scale.copy()
            updated[axis_index] = max(0.1, self._drag_start_scale[axis_index] + projected_delta * 0.01)
            self.object_scale_changed.emit(tuple(float(value) for value in updated))
        else:
            updated = self._drag_start_rotation.copy()
            updated[axis_index] = self._drag_start_rotation[axis_index] + projected_delta * 0.6
            self.object_rotation_changed.emit(tuple(float(value) for value in updated))
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_axis is not None:
            self._drag_axis = None
            self._drag_kind = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _gradient_color(self, t: float, settings: PreviewSettings) -> np.ndarray:
        left = np.asarray(settings.gradient_left, dtype=float)
        mid = np.asarray(settings.gradient_mid, dtype=float)
        right = np.asarray(settings.gradient_right, dtype=float)
        if t <= 0.5:
            local = t / 0.5 if 0.5 > 0 else 0.0
            return left * (1.0 - local) + mid * local
        local = (t - 0.5) / 0.5 if 0.5 > 0 else 0.0
        return mid * (1.0 - local) + right * local

    def _iteration_palette(self, settings: PreviewSettings) -> np.ndarray:
        count = max(1, int(settings.iteration_count))
        if not settings.gradient_enabled:
            return np.tile(np.asarray(settings.color, dtype=float), (count, 1))
        if count == 1:
            return np.asarray([settings.gradient_left], dtype=float)
        speed = max(0.25, float(settings.gradient_speed))
        colors = []
        for index in range(count):
            t = index / float(count - 1)
            t = np.clip(pow(t, 1.0 / speed), 0.0, 1.0)
            colors.append(self._gradient_color(float(t), settings))
        return np.asarray(colors, dtype=float)

    def _face_colors(self, vertices: np.ndarray, faces: np.ndarray, alpha: float, settings: PreviewSettings) -> np.ndarray:
        triangles = vertices[faces]
        centers = triangles.mean(axis=1)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(lengths, 1e-6)

        iterations = max(1, int(settings.iteration_count))
        palette = self._iteration_palette(settings) / 255.0
        faces_per_iteration = max(1, len(faces) // iterations)
        face_iterations = np.minimum(np.arange(len(faces)) // faces_per_iteration, iterations - 1)
        base = palette[face_iterations]
        ambient = np.clip(settings.ambient_strength, 0.0, 2.0)
        diffuse = np.clip(settings.diffuse_strength, 0.0, 4.0)
        result = base * ambient

        for enabled, light_position, light_color in zip(settings.light_enabled, settings.light_positions, settings.light_colors):
            if not enabled:
                continue
            light = np.asarray(light_color, dtype=float) / 255.0
            to_light = np.asarray(light_position, dtype=float) - centers
            distances = np.linalg.norm(to_light, axis=1, keepdims=True)
            directions = to_light / np.maximum(distances, 1e-6)
            intensity = np.maximum(0.0, np.sum(normals * directions, axis=1, keepdims=True))
            attenuation = 1.0 / (1.0 + 0.03 * np.square(distances))
            result += diffuse * intensity * attenuation * base * light
        rgba = np.concatenate([np.clip(result, 0.0, 1.0), np.full((len(faces), 1), alpha)], axis=1)
        return rgba.astype(np.float32)

    def _wire_edges(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(lengths, 1e-6)

        edge_faces: dict[tuple[int, int], list[int]] = {}
        for face_index, face in enumerate(faces):
            for start, end in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edge = tuple(sorted((int(start), int(end))))
                edge_faces.setdefault(edge, []).append(face_index)

        visible_edges: list[tuple[int, int]] = []
        for edge, adjacent_faces in edge_faces.items():
            if len(adjacent_faces) != 2:
                visible_edges.append(edge)
                continue
            first_normal = normals[adjacent_faces[0]]
            second_normal = normals[adjacent_faces[1]]
            if abs(float(np.dot(first_normal, second_normal))) < 0.999:
                visible_edges.append(edge)

        if not visible_edges:
            return np.zeros((0, 2), dtype=np.int32)
        return np.asarray(visible_edges, dtype=np.int32)

    def _render_single_software_view(self, camera: dict, size: QtCore.QSize, transparent_background: bool = False) -> QtGui.QImage:
        image = self._blank_image(size, transparent_background=transparent_background)
        settings = self._current_settings
        if settings is None:
            return image

        painter = QtGui.QPainter(image)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        self._draw_floor(painter, camera, size)

        vertices = self._current_vertices
        faces = self._current_faces
        if len(vertices) and len(faces):
            projected, depth, eye, forward = self._project_vertices(vertices, camera, size)
            if settings.hollow:
                iterations = max(1, int(settings.iteration_count))
                palette = self._iteration_palette(settings)
                vertices_per_iteration = max(1, len(vertices) // iterations)
                faces_per_iteration = max(1, len(faces) // iterations)
                lit_gain = settings.ambient_strength + sum(0.25 for enabled in settings.light_enabled if enabled) * settings.diffuse_strength
                for iteration in range(iterations):
                    vertex_start = iteration * vertices_per_iteration
                    vertex_end = min(len(vertices), vertex_start + vertices_per_iteration)
                    face_start = iteration * faces_per_iteration
                    face_end = min(len(faces), face_start + faces_per_iteration)
                    iteration_vertices = vertices[vertex_start:vertex_end]
                    iteration_faces = faces[face_start:face_end] - vertex_start
                    if len(iteration_vertices) == 0 or len(iteration_faces) == 0:
                        continue
                    iter_projected, iter_depth, _, _ = self._project_vertices(iteration_vertices, camera, size)
                    edges = self._wire_edges(iteration_vertices, iteration_faces)
                    lit_color = np.clip((palette[iteration] / 255.0) * lit_gain, 0.0, 1.0) * 255.0
                    painter.setPen(
                        QtGui.QPen(
                            QtGui.QColor(int(lit_color[0]), int(lit_color[1]), int(lit_color[2]), int(settings.alpha * 255)),
                            max(1.0, settings.wire_thickness * 2.0),
                        )
                    )
                    for start_index, end_index in edges:
                        if iter_depth[start_index] <= 0.01 or iter_depth[end_index] <= 0.01:
                            continue
                        painter.drawLine(
                            QtCore.QPointF(float(iter_projected[start_index, 0]), float(iter_projected[start_index, 1])),
                            QtCore.QPointF(float(iter_projected[end_index, 0]), float(iter_projected[end_index, 1])),
                        )
            else:
                face_colors = self._face_colors(vertices, faces, settings.alpha, settings)
                centers = vertices[faces].mean(axis=1)
                face_depth = (centers - eye) @ forward
                order = np.argsort(face_depth)[::-1]
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                for face_index in order:
                    face = faces[face_index]
                    if np.any(depth[face] <= 0.01):
                        continue
                    polygon = QtGui.QPolygonF([
                        QtCore.QPointF(float(projected[vertex_index, 0]), float(projected[vertex_index, 1]))
                        for vertex_index in face
                    ])
                    rgba = face_colors[face_index]
                    painter.setBrush(QtGui.QBrush(QtGui.QColor(
                        int(rgba[0] * 255),
                        int(rgba[1] * 255),
                        int(rgba[2] * 255),
                        int(rgba[3] * 255),
                    )))
                    painter.drawPolygon(polygon)

        self._draw_object_gizmo(painter, camera, size)
        painter.end()
        return image

    def _blank_stereo_canvas(self, size: QtCore.QSize, transparent_background: bool = False) -> QtGui.QImage:
        canvas = QtGui.QImage(max(1, size.width()), max(1, size.height()), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        if transparent_background:
            canvas.fill(QtCore.Qt.GlobalColor.transparent)
        else:
            canvas.fill(QtGui.QColor(0, 0, 0, 255))
        return canvas

    def _compose_shifted_eye(
        self,
        image: QtGui.QImage,
        offset_px: int,
        transparent_background: bool = False,
    ) -> tuple[QtGui.QImage, QtCore.QRectF]:
        width = max(1, image.width())
        height = max(1, image.height())
        crop_px = min(abs(offset_px), width - 1)
        visible_width = max(1, width - crop_px)
        dest_x = max(0, offset_px)
        source_x = max(0, -offset_px)
        composed = self._blank_stereo_canvas(image.size(), transparent_background=transparent_background)
        painter = QtGui.QPainter(composed)
        painter.drawImage(
            QtCore.QRectF(float(dest_x), 0.0, float(visible_width), float(height)),
            image,
            QtCore.QRectF(float(source_x), 0.0, float(visible_width), float(height)),
        )
        painter.end()
        visible_rect = QtCore.QRectF(float(dest_x), 0.0, float(visible_width), float(height))
        return composed, visible_rect

    def _border_px(self, size: QtCore.QSize, settings: PreviewSettings | None) -> int:
        if settings is None or not settings.stereo_border_enabled:
            return 0
        return max(1, int(round(min(size.width(), size.height()) * (settings.stereo_border_thickness / 100.0))))

    def _outline_px(self, size: QtCore.QSize, settings: PreviewSettings | None) -> int:
        if settings is None or not settings.stereo_outline_enabled:
            return 0
        return max(1, int(round(min(size.width(), size.height()) * (settings.stereo_outline_thickness / 100.0))))


    def _draw_frame_lines(self, painter: QtGui.QPainter, rect: QtCore.QRectF, color: QtGui.QColor, width: float) -> None:
        pen = QtGui.QPen(color, width)
        painter.setPen(pen)
        left = rect.left()
        top = rect.top()
        right = rect.right()
        bottom = rect.bottom()
        painter.drawLine(QtCore.QPointF(left, top), QtCore.QPointF(right, top))
        painter.drawLine(QtCore.QPointF(left, bottom), QtCore.QPointF(right, bottom))
        painter.drawLine(QtCore.QPointF(left, top), QtCore.QPointF(left, bottom))
        painter.drawLine(QtCore.QPointF(right, top), QtCore.QPointF(right, bottom))

    def _apply_stereo_border(self, image: QtGui.QImage, settings: PreviewSettings | None, rect: QtCore.QRectF | None = None) -> QtGui.QImage:
        border_px = self._border_px(image.size(), settings)
        if border_px <= 0:
            return image
        bordered = image.convertToFormat(QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        painter = QtGui.QPainter(bordered)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        target = rect if rect is not None else QtCore.QRectF(0.0, 0.0, float(image.width()), float(image.height()))
        segment_px = max(1, int(round(border_px / 3.0)))
        bands = (
            (QtGui.QColor(255, 255, 255, 255), segment_px),
            (QtGui.QColor(0, 0, 0, 255), segment_px),
            (QtGui.QColor(255, 255, 255, 255), max(1, border_px - segment_px * 2)),
        )
        consumed = 0
        for color, width in bands:
            inset = consumed + width / 2.0
            draw_rect = QtCore.QRectF(
                target.x() + inset,
                target.y() + inset,
                max(1.0, target.width() - 2.0 * inset - 1.0),
                max(1.0, target.height() - 2.0 * inset - 1.0),
            )
            self._draw_frame_lines(painter, draw_rect, color, float(width))
            consumed += width
        painter.end()
        return bordered

    def _apply_stereo_outline(self, image: QtGui.QImage, settings: PreviewSettings | None, rect: QtCore.QRectF | None = None) -> QtGui.QImage:
        outline_px = self._outline_px(image.size(), settings)
        if outline_px <= 0:
            return image
        outlined = image.convertToFormat(QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        painter = QtGui.QPainter(outlined)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        target = rect if rect is not None else QtCore.QRectF(0.0, 0.0, float(image.width()), float(image.height()))
        inset = outline_px / 2.0
        draw_rect = QtCore.QRectF(
            target.x() + inset,
            target.y() + inset,
            max(1.0, target.width() - 2.0 * inset - 1.0),
            max(1.0, target.height() - 2.0 * inset - 1.0),
        )
        self._draw_frame_lines(painter, draw_rect, QtGui.QColor(0, 0, 0, 255), float(outline_px))
        painter.end()
        return outlined

    def _stereo_window_rect(self, size: QtCore.QSize, shift_px: int) -> QtCore.QRectF:
        width = max(1, size.width())
        height = max(1, size.height())
        crop_px = min(abs(shift_px), width - 1)
        inset = crop_px / 2.0
        return QtCore.QRectF(float(inset), 0.0, float(max(1, width - crop_px)), float(height))

    def _crop_image_to_rect(self, image: QtGui.QImage, rect: QtCore.QRectF) -> QtGui.QImage:
        x = max(0, int(round(rect.x())))
        y = max(0, int(round(rect.y())))
        width = max(1, min(image.width() - x, int(round(rect.width()))))
        height = max(1, min(image.height() - y, int(round(rect.height()))))
        return image.copy(x, y, width, height)

    def _render_stereo_pair(self, per_eye_size: QtCore.QSize, mode: str, transparent_background: bool = False) -> QtGui.QImage:
        settings = self._current_settings
        if settings is None:
            return self._blank_image(QtCore.QSize(per_eye_size.width() * 2, per_eye_size.height()), transparent_background=transparent_background)
        left_eye_camera = self._camera_with_eye_offset(-settings.eye_separation / 2.0)
        right_eye_camera = self._camera_with_eye_offset(settings.eye_separation / 2.0)
        left = self._render_single_software_view(left_eye_camera, per_eye_size, transparent_background=transparent_background)
        right = self._render_single_software_view(right_eye_camera, per_eye_size, transparent_background=transparent_background)

        shift_px = int(round((settings.stereo_window / 200.0) * per_eye_size.width()))
        left_rect = QtCore.QRectF(0.0, 0.0, float(left.width()), float(left.height()))
        right_rect = QtCore.QRectF(0.0, 0.0, float(right.width()), float(right.height()))
        if shift_px:
            left, left_rect = self._compose_shifted_eye(left, -shift_px, transparent_background=transparent_background)
            right, right_rect = self._compose_shifted_eye(right, shift_px, transparent_background=transparent_background)
        left = self._apply_stereo_outline(left, settings, left_rect)
        right = self._apply_stereo_outline(right, settings, right_rect)
        left = self._apply_stereo_border(left, settings, left_rect)
        right = self._apply_stereo_border(right, settings, right_rect)

        if settings.stereo_crop_enabled and shift_px:
            left = self._crop_image_to_rect(left, left_rect)
            right = self._crop_image_to_rect(right, right_rect)
        display_left = right if mode == "Cross View" else left
        display_right = left if mode == "Cross View" else right
        composite = self._blank_image(QtCore.QSize(display_left.width() + display_right.width(), max(display_left.height(), display_right.height())), transparent_background=transparent_background)
        painter = QtGui.QPainter(composite)
        painter.drawImage(0, 0, display_left)
        painter.drawImage(display_left.width(), 0, display_right)
        painter.end()
        return composite

    def _render_anaglyph(self, size: QtCore.QSize, transparent_background: bool = False) -> QtGui.QImage:
        settings = self._current_settings
        if settings is None:
            return self._blank_image(size, transparent_background=transparent_background)
        left_eye_camera = self._camera_with_eye_offset(-settings.eye_separation / 2.0)
        right_eye_camera = self._camera_with_eye_offset(settings.eye_separation / 2.0)
        left = self._render_single_software_view(left_eye_camera, size, transparent_background=transparent_background).convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        right = self._render_single_software_view(right_eye_camera, size, transparent_background=transparent_background).convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        effective_eye_width = max(1, size.width() // 2)
        shift_px = int(round((settings.stereo_window / 200.0) * effective_eye_width))
        visible_rect = QtCore.QRectF(0.0, 0.0, float(size.width()), float(size.height()))
        if shift_px:
            left, _ = self._compose_shifted_eye(left, -shift_px, transparent_background=transparent_background)
            right, _ = self._compose_shifted_eye(right, shift_px, transparent_background=transparent_background)
            left = left.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
            right = right.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
            visible_rect = self._stereo_window_rect(size, shift_px)
        result = self._blank_image(size, transparent_background=transparent_background).convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        for y in range(size.height()):
            for x in range(size.width()):
                left_color = QtGui.QColor(left.pixel(x, y))
                right_color = QtGui.QColor(right.pixel(x, y))
                result.setPixelColor(x, y, QtGui.QColor(left_color.red(), right_color.green(), right_color.blue()))
        result = self._apply_stereo_outline(result, settings, visible_rect).convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        result = self._apply_stereo_border(result, settings, visible_rect).convertToFormat(QtGui.QImage.Format.Format_ARGB32)
        if settings.stereo_crop_enabled and shift_px:
            result = self._crop_image_to_rect(result, visible_rect)
        return result


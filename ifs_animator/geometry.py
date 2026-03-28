from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import trimesh


@dataclass(frozen=True)
class ShapeSettings:
    shape: str
    fold_mode: str
    fold_count: int
    size_x: float
    size_y: float
    size_z: float
    target_vertices: int
    target_faces: int
    hollow: bool
    color: Tuple[int, int, int]


@dataclass(frozen=True)
class TransformSettings:
    scale: Tuple[float, float, float]
    rotation_deg: Tuple[float, float, float]
    translation: Tuple[float, float, float]
    iterations: int


def _rotation_matrix_xyz(rotation_deg: Tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.radians(rotation_deg)

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return rot_z @ rot_y @ rot_x


def _make_mesh(settings: ShapeSettings) -> trimesh.Trimesh:
    sx, sy, sz = settings.size_x, settings.size_y, settings.size_z
    shape = settings.shape.lower()
    sections = max(12, settings.target_faces // 3)
    sphere_subdivisions = max(1, min(5, round(np.log2(max(settings.target_faces, 20) / 20.0))))
    torus_major_sections = max(12, settings.target_faces // 6)
    torus_minor_sections = max(8, settings.target_vertices // 12)

    if shape == "cube":
        mesh = trimesh.creation.box(extents=(sx, sy, sz))
    elif shape == "cylinder":
        mesh = trimesh.creation.cylinder(radius=max(sx, sy) / 2.0, height=sz, sections=sections)
        mesh.apply_scale((sx / max(sx, sy), sy / max(sx, sy), 1.0))
    elif shape == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=sphere_subdivisions, radius=0.5)
        mesh.apply_scale((sx, sy, sz))
    elif shape == "tetrahedron":
        mesh = _tetrahedron_mesh((sx, sy, sz))
    elif shape == "torus":
        major_radius = max(sx, sy) * 0.35
        minor_radius = max(min(sx, sy) * 0.15, 0.05)
        mesh = trimesh.creation.torus(
            major_radius=major_radius,
            minor_radius=minor_radius,
            major_sections=torus_major_sections,
            minor_sections=torus_minor_sections,
        )
        mesh.apply_scale((1.0, sy / max(sx, 0.001), sz / max(sx, 0.001)))
    elif shape == "sierpinski tetrahedron":
        depth = max(1, min(4, settings.target_faces // 220))
        mesh = _sierpinski_tetrahedron((sx, sy, sz), depth)
    elif shape == "menger":
        depth = max(1, min(3, settings.target_faces // 500))
        mesh = _menger_sponge((sx, sy, sz), depth)
    elif shape == "jerusalem cube":
        depth = max(1, min(2, settings.target_faces // 900))
        mesh = _jerusalem_cube((sx, sy, sz), depth)
    elif shape == "amazing box":
        depth = max(1, min(4, settings.target_faces // 350))
        mesh = _amazing_box((sx, sy, sz), depth)
    elif shape == "mirror fold":
        depth = max(2, min(5, settings.target_faces // 220))
        mesh = _mirror_fold((sx, sy, sz), depth)
    elif shape == "polyfold":
        folds = max(5, min(12, settings.target_vertices // 18))
        mesh = _polyfold((sx, sy, sz), folds)
    else:
        raise ValueError(f"Unsupported shape: {settings.shape}")

    mesh = mesh.process(validate=True)
    mesh.vertices -= mesh.center_mass
    return mesh


def _menger_sponge(size: tuple[float, float, float], depth: int) -> trimesh.Trimesh:
    boxes = [(np.zeros(3, dtype=float), np.array(size, dtype=float))]
    for _ in range(depth):
        next_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        for center, extents in boxes:
            child_extents = extents / 3.0
            offsets = [-1, 0, 1]
            for ix in offsets:
                for iy in offsets:
                    for iz in offsets:
                        zeros = sum(value == 0 for value in (ix, iy, iz))
                        if zeros >= 2:
                            continue
                        offset = child_extents * np.array([ix, iy, iz], dtype=float)
                        next_boxes.append((center + offset, child_extents))
        boxes = next_boxes

    meshes = []
    for center, extents in boxes:
        box = trimesh.creation.box(extents=extents)
        box.apply_translation(center)
        meshes.append(box)
    return trimesh.util.concatenate(meshes)


def _tetrahedron_mesh(extents: tuple[float, float, float]) -> trimesh.Trimesh:
    sx, sy, sz = extents
    vertices = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.9428, 0.0, -0.3333],
            [-0.4714, 0.8165, -0.3333],
            [-0.4714, -0.8165, -0.3333],
        ],
        dtype=float,
    )
    vertices *= np.array([sx, sy, sz], dtype=float) * 0.5
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 1],
            [1, 3, 2],
        ],
        dtype=np.int64,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _sierpinski_tetrahedron(size: tuple[float, float, float], depth: int) -> trimesh.Trimesh:
    base_vertices = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.9428, 0.0, -0.3333],
            [-0.4714, 0.8165, -0.3333],
            [-0.4714, -0.8165, -0.3333],
        ],
        dtype=float,
    )
    centers = [np.zeros(3, dtype=float)]
    scale = 1.0
    for _ in range(depth):
        next_centers: list[np.ndarray] = []
        for center in centers:
            for corner in base_vertices:
                next_centers.append(center + corner * (scale * 0.5))
        centers = next_centers
        scale *= 0.5

    meshes = []
    extents = tuple(float(component) * scale for component in size)
    for center in centers:
        tetra = _tetrahedron_mesh(extents)
        tetra.apply_translation(center * np.array(size, dtype=float) * 0.5)
        meshes.append(tetra)
    return trimesh.util.concatenate(meshes)


def _jerusalem_segments(scale: float) -> list[tuple[float, float]]:
    arm = scale / 6.0
    center = scale - (2.0 * arm)
    return [
        (-scale, -scale + arm),
        (-center / 2.0, center / 2.0),
        (scale - arm, scale),
    ]


def _jerusalem_cube(size: tuple[float, float, float], depth: int) -> trimesh.Trimesh:
    cells = [(np.zeros(3, dtype=float), 1.0)]
    for _ in range(depth):
        next_cells: list[tuple[np.ndarray, float]] = []
        for center, scale in cells:
            x_segments = _jerusalem_segments(scale)
            y_segments = _jerusalem_segments(scale)
            z_segments = _jerusalem_segments(scale)
            for xs in x_segments:
                for ys in y_segments:
                    for zs in z_segments:
                        mids = [abs((segment[0] + segment[1]) * 0.5) < 1e-6 for segment in (xs, ys, zs)]
                        if sum(mids) >= 2:
                            continue
                        extents = np.array(
                            [xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]],
                            dtype=float,
                        )
                        child_center = np.array(
                            [(xs[0] + xs[1]) * 0.5, (ys[0] + ys[1]) * 0.5, (zs[0] + zs[1]) * 0.5],
                            dtype=float,
                        )
                        next_cells.append((center + child_center, float(extents.max() * 0.5)))
        cells = next_cells

    meshes = []
    scale_size = np.array(size, dtype=float) * 0.5
    for center, scale in cells:
        extents = np.full(3, max(scale * 2.0, 0.02), dtype=float) * scale_size
        box = trimesh.creation.box(extents=extents)
        box.apply_translation(center * scale_size)
        meshes.append(box)
    return trimesh.util.concatenate(meshes)


def _amazing_box(size: tuple[float, float, float], depth: int) -> trimesh.Trimesh:
    base_extents = np.array(size, dtype=float)
    transforms: list[tuple[np.ndarray, np.ndarray, float]] = [(np.zeros(3, dtype=float), np.zeros(3, dtype=float), 1.0)]

    corner_dirs = [
        np.array([sx, sy, sz], dtype=float)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]

    for level in range(depth):
        next_transforms: list[tuple[np.ndarray, np.ndarray, float]] = []
        shrink = 0.5 + level * 0.03
        for center, rotation, scale in transforms:
            next_transforms.append((center, rotation, scale))
            for index, direction in enumerate(corner_dirs):
                child_scale = scale * 0.45
                offset = direction * (base_extents * scale * 0.34)
                child_rotation = rotation + np.array([
                    12.0 + index * 2.0,
                    18.0 - index,
                    10.0 + index * 1.5,
                ])
                next_center = center + offset * shrink
                next_transforms.append((next_center, child_rotation, child_scale))
        transforms = next_transforms[: 1 + 8 * (level + 1) * 8]

    meshes = []
    for center, rotation, scale in transforms:
        box = trimesh.creation.box(extents=base_extents * max(scale, 0.08))
        transform = np.eye(4)
        transform[:3, :3] = _rotation_matrix_xyz(tuple(rotation))
        transform[:3, 3] = center
        box.apply_transform(transform)
        meshes.append(box)
    return trimesh.util.concatenate(meshes)


def _polyfold(size: tuple[float, float, float], folds: int) -> trimesh.Trimesh:
    sx, sy, sz = size
    meshes = []
    core = trimesh.creation.box(extents=(sx * 0.45, sy * 0.45, sz * 0.45))
    meshes.append(core)

    arm_length = max(sx, sy) * 0.52
    arm_thickness = max(min(sx, sy) * 0.16, 0.08)
    for index in range(folds):
        angle = (2.0 * np.pi * index) / folds
        radial = np.array([np.cos(angle), np.sin(angle), 0.0], dtype=float)
        tangent = np.array([-np.sin(angle), np.cos(angle), 0.0], dtype=float)

        arm = trimesh.creation.box(extents=(arm_length, arm_thickness, sz * 0.28))
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack((radial, tangent, np.array([0.0, 0.0, 1.0], dtype=float)))
        transform[:3, 3] = radial * arm_length * 0.36
        arm.apply_transform(transform)
        meshes.append(arm)

        mirror = arm.copy()
        mirror.apply_translation(np.array([0.0, 0.0, sz * 0.18 * ((-1) ** index)], dtype=float))
        meshes.append(mirror)

        tip = _tetrahedron_mesh((sx * 0.26, sy * 0.26, sz * 0.26))
        tip_transform = np.eye(4)
        tip_transform[:3, :3] = transform[:3, :3]
        tip_transform[:3, 3] = radial * arm_length * 0.74
        tip.apply_transform(tip_transform)
        meshes.append(tip)

    return trimesh.util.concatenate(meshes)


def _octahedron_mesh(extents: tuple[float, float, float]) -> trimesh.Trimesh:
    sx, sy, sz = extents
    vertices = np.array(
        [
            [ sx * 0.5, 0.0, 0.0],
            [-sx * 0.5, 0.0, 0.0],
            [0.0,  sy * 0.5, 0.0],
            [0.0, -sy * 0.5, 0.0],
            [0.0, 0.0,  sz * 0.5],
            [0.0, 0.0, -sz * 0.5],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int64,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _mirror_fold(size: tuple[float, float, float], depth: int) -> trimesh.Trimesh:
    base_scale = 1.0
    points = [np.array([0.12, -0.18, 0.08], dtype=float)]
    for level in range(depth):
        next_points: list[np.ndarray] = []
        for point in points:
            for signs in (
                np.array([1.0, 1.0, 1.0], dtype=float),
                np.array([-1.0, 1.0, 1.0], dtype=float),
                np.array([1.0, -1.0, 1.0], dtype=float),
                np.array([1.0, 1.0, -1.0], dtype=float),
            ):
                folded = np.abs(point * signs)
                folded = np.clip(folded * 1.55 - 0.42, -1.0, 1.0)
                twist = np.array(
                    [folded[1] - folded[2], folded[2] - folded[0], folded[0] - folded[1]],
                    dtype=float,
                ) * (0.18 + level * 0.03)
                candidate = folded + twist
                if np.linalg.norm(candidate) <= 1.45:
                    next_points.append(candidate)
        if not next_points:
            break
        points = next_points[: max(12, min(220, len(next_points)))]
        base_scale *= 0.72

    meshes = []
    scale_vec = np.array(size, dtype=float) * 0.5
    for index, point in enumerate(points):
        local_scale = max(0.12, base_scale * (0.92 + 0.08 * ((index % 5) / 4.0)))
        extents = tuple(scale_vec * local_scale * np.array([0.9, 0.9, 1.1], dtype=float))
        mesh = _octahedron_mesh(extents)
        transform = np.eye(4)
        transform[:3, :3] = _rotation_matrix_xyz((point[0] * 140.0, point[1] * 160.0, point[2] * 180.0))
        transform[:3, 3] = point * scale_vec * 0.9
        mesh.apply_transform(transform)
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)



def _rotation_z_matrix(angle_deg: float) -> np.ndarray:
    angle = np.radians(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _apply_fold_operator(
    vertices: np.ndarray,
    faces: np.ndarray,
    mode: str,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    fold_mode = (mode or "None").strip().lower()
    fold_count = max(2, int(count))
    if fold_mode == "none":
        return vertices, faces

    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    vertex_offset = 0

    def append_copy(matrix: np.ndarray, mirrored: bool = False) -> None:
        nonlocal vertex_offset
        transformed = vertices @ matrix.T
        face_block = faces[:, [0, 2, 1]] if mirrored else faces
        all_vertices.append(transformed)
        all_faces.append(face_block + vertex_offset)
        vertex_offset += len(vertices)

    if fold_mode == "mirror":
        append_copy(np.identity(3, dtype=float), mirrored=False)
        append_copy(np.diag(np.array([-1.0, 1.0, 1.0], dtype=float)), mirrored=True)
    elif fold_mode == "polyfold":
        for index in range(fold_count):
            append_copy(_rotation_z_matrix((360.0 * index) / fold_count), mirrored=False)
    elif fold_mode == "symmetry":
        mirror = np.diag(np.array([-1.0, 1.0, 1.0], dtype=float))
        for index in range(fold_count):
            rotation = _rotation_z_matrix((360.0 * index) / fold_count)
            append_copy(rotation, mirrored=False)
            append_copy(rotation @ mirror, mirrored=True)
    else:
        return vertices, faces

    return np.vstack(all_vertices).astype(np.float32), np.vstack(all_faces).astype(np.int32)


def build_ifs_geometry(
    shape_settings: ShapeSettings,
    transform_settings: TransformSettings,
) -> tuple[np.ndarray, np.ndarray]:
    base_mesh = _make_mesh(shape_settings)

    base_vertices = np.asarray(base_mesh.vertices, dtype=np.float32)
    faces = np.asarray(base_mesh.faces, dtype=np.int32)

    scale_matrix = np.diag(np.array(transform_settings.scale, dtype=float))
    rotation_matrix = _rotation_matrix_xyz(transform_settings.rotation_deg)
    step_matrix = rotation_matrix @ scale_matrix
    step_translation = np.array(transform_settings.translation, dtype=float)

    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    current_matrix = np.identity(3, dtype=float)
    current_translation = np.zeros(3, dtype=float)
    vertex_offset = 0

    iterations = max(1, transform_settings.iterations)
    for _ in range(iterations):
        transformed = (base_vertices @ current_matrix.T) + current_translation
        iter_vertices, iter_faces = _apply_fold_operator(
            transformed,
            faces,
            shape_settings.fold_mode,
            shape_settings.fold_count,
        )
        all_vertices.append(iter_vertices)
        all_faces.append(iter_faces + vertex_offset)
        vertex_offset += len(iter_vertices)
        current_matrix = current_matrix @ step_matrix
        current_translation = current_translation @ step_matrix.T + step_translation

    return np.vstack(all_vertices).astype(np.float32), np.vstack(all_faces).astype(np.int32)

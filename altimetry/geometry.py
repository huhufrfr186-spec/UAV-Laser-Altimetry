from __future__ import annotations

import json
from dataclasses import dataclass
from math import atan2, isfinite, tan
from pathlib import Path

import numpy as np

from .replay import ordered_times, write_csv


def _cv2():
    import cv2

    return cv2


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if vector.shape != (3,) or not isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite nonzero three-dimensional direction.")
    return vector / norm


def intersect_plane(origin: np.ndarray, direction: np.ndarray, elevation_m: float) -> np.ndarray | None:
    if abs(direction[2]) < 1e-10:
        return None
    distance = (elevation_m - origin[2]) / direction[2]
    return origin + distance * direction if distance > 0 else None


@dataclass(frozen=True)
class Camera:
    intrinsics: np.ndarray
    distortion: np.ndarray
    rotation_camera_to_world: np.ndarray
    origin_m: np.ndarray

    @classmethod
    def from_pose(cls, intrinsics, distortion, world_from_camera) -> Camera:
        intrinsics = np.asarray(intrinsics, dtype=float)
        distortion = np.asarray(distortion, dtype=float)
        pose = np.asarray(world_from_camera, dtype=float)
        if (
            pose.shape != (4, 4) or not np.allclose(pose[3], [0, 0, 0, 1])
            or intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1])
            or not np.isfinite(pose).all() or not np.isfinite(distortion).all()
        ):
            raise ValueError("Invalid camera calibration or pose.")
        rotation = pose[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
            raise ValueError("Camera-to-world rotation must be a proper rotation.")
        return cls(intrinsics, distortion, rotation, pose[:3, 3])

    def backproject(self, pixels: np.ndarray, elevation_m: float) -> tuple[np.ndarray, np.ndarray]:
        cv2 = _cv2()
        normalized = cv2.undistortPoints(
            np.asarray(pixels, dtype=float).reshape(-1, 1, 2), self.intrinsics, self.distortion,
        ).reshape(-1, 2)
        rays = np.column_stack((normalized, np.ones(len(normalized)))) @ self.rotation_camera_to_world.T
        z = rays[:, 2]
        intersection = np.divide(
            elevation_m - self.origin_m[2], z, out=np.full_like(z, np.nan), where=np.abs(z) > 1e-10,
        )
        return (self.origin_m + rays * intersection[:, None])[:, :2], intersection > 0

    def project(self, point: np.ndarray) -> np.ndarray | None:
        camera_point = self.rotation_camera_to_world.T @ (point - self.origin_m)
        if camera_point[2] <= 0:
            return None
        image, _ = _cv2().projectPoints(
            camera_point[None], np.zeros(3), np.zeros(3), self.intrinsics, self.distortion,
        )
        return image[0, 0]


def signed_edge_distance(
    image: np.ndarray, camera: Camera, beam_origin_m: np.ndarray, beam_direction: np.ndarray,
    platform_height_m: float, hsv_bands: list[list[list[int]]], min_contour_area_px: float,
    border_px: int,
) -> float | None:
    cv2 = _cv2()
    image_height, image_width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    for lower, upper in hsv_bands:
        mask |= cv2.inRange(hsv, np.asarray(lower, np.uint8), np.asarray(upper, np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= min_contour_area_px]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    hit = intersect_plane(np.asarray(beam_origin_m, dtype=float), _unit(beam_direction), platform_height_m)
    if hit is None:
        return None
    projected_hit = camera.project(hit)
    if projected_hit is None or not (0 <= projected_hit[0] < image_width and 0 <= projected_hit[1] < image_height):
        return None
    pixels = contour[:, 0]
    points, valid = camera.backproject(pixels, platform_height_m)
    near_border = np.column_stack((
        pixels[:, 0] <= border_px, pixels[:, 1] <= border_px,
        pixels[:, 0] >= image_width - 1 - border_px, pixels[:, 1] >= image_height - 1 - border_px,
    ))
    clipped = np.any(near_border & np.roll(near_border, -1, axis=0), axis=1)
    vector = np.roll(points, -1, axis=0) - points
    squared_length = np.sum(vector ** 2, axis=1)
    keep = valid & np.roll(valid, -1) & ~clipped & (squared_length > 1e-12)
    if not np.any(keep):
        return None
    start, delta = points[keep], vector[keep]
    fraction = np.clip(np.sum((hit[:2] - start) * delta, axis=1) / squared_length[keep], 0, 1)
    closest = start + fraction[:, None] * delta
    distance = float(np.min(np.linalg.norm(hit[:2] - closest, axis=1)))
    side = cv2.pointPolygonTest(contour, tuple(map(float, projected_hit)), False)
    return distance if side >= 0 else -distance


def extract_edges(manifest_path: str | Path, output_path: str | Path) -> None:
    manifest_path = Path(manifest_path)
    with manifest_path.open(encoding="utf-8-sig") as stream:
        manifest = json.load(stream)
    frames = manifest["frames"]
    times = ordered_times((frame["time_s"] for frame in frames), "Image frames")
    rows = []
    for time, frame in zip(times, frames):
        edge = None
        if frame.get("image"):
            image_path = manifest_path.parent / frame["image"]
            encoded = np.fromfile(image_path, dtype=np.uint8)
            image = _cv2().imdecode(encoded, _cv2().IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode {image_path}.")
            camera = Camera.from_pose(manifest["intrinsics"], manifest.get("distortion", []), frame["world_from_camera"])
            edge = signed_edge_distance(
                image, camera, frame["beam_origin_m"], frame["beam_direction_world"],
                manifest["platform_height_m"], manifest["hsv_bands"],
                manifest.get("min_contour_area_px", 100), manifest.get("border_px", 1),
            )
        rows.append({"time_s": time, "edge_distance_m": edge})
    write_csv(output_path, rows, ("time_s", "edge_distance_m"))


@dataclass(frozen=True)
class Footprint:
    overlap: bool
    return_label: str
    slant_range_m: float | None
    ground_energy: float
    platform_energy: float
    side_energy: float


def _wall_distance(origin, ray, polygon, top_height: float) -> float:
    start = polygon
    edges = np.roll(polygon, -1, axis=0) - start
    offset = start - origin[:2]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    determinant = cross(ray[:2], edges)
    nonparallel = np.abs(determinant) > 1e-10
    distance = np.divide(cross(offset, edges), determinant, out=np.zeros_like(determinant), where=nonparallel)
    fraction = np.divide(cross(offset, ray[:2]), determinant, out=np.zeros_like(determinant), where=nonparallel)
    height = origin[2] + distance * ray[2]
    valid = nonparallel & (distance > 0) & (fraction >= 0) & (fraction <= 1) & (height >= 0) & (height <= top_height)
    return float(np.min(distance[valid])) if np.any(valid) else np.inf


def trace_footprint(
    origin_m: np.ndarray, beam_direction: np.ndarray, half_angle_rad: float, platform_height_m: float,
    platform_polygon_m: np.ndarray, platform_to_ground_reflectance: float = 1.0, side_to_ground_reflectance: float = 1.0,
) -> Footprint:
    cv2 = _cv2()
    origin = np.asarray(origin_m, dtype=float)
    direction = _unit(beam_direction)
    polygon = np.asarray(platform_polygon_m, dtype=np.float32)
    if (
        origin.shape != (3,) or not np.all(np.isfinite(origin)) or direction[2] >= 0
        or not 0 < platform_height_m < origin[2] or not 0 < half_angle_rad < np.pi / 2
        or polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
        or not np.isfinite(polygon).all() or cv2.contourArea(polygon) == 0
        or any(not isfinite(value) or value <= 0 for value in (platform_to_ground_reflectance, side_to_ground_reflectance))
    ):
        raise ValueError("Invalid polygon, rangefinder pose, beam half-angle, or reflectance.")
    across = _unit(np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))]))
    along = np.cross(direction, across)
    components = np.linspace(-np.sqrt(0.5), np.sqrt(0.5), 5)
    sums = np.zeros(3)
    energy = np.zeros(3)
    reflectance = (1.0, platform_to_ground_reflectance, side_to_ground_reflectance)
    for u in components:
        for v in components:
            radius_squared = u * u + v * v
            ray = _unit(direction + tan(half_angle_rad) * (u * across + v * along))
            if ray[2] >= 0:
                continue
            top = intersect_plane(origin, ray, platform_height_m)
            on_top = cv2.pointPolygonTest(polygon, tuple(map(float, top[:2])), False) >= 0
            if on_top:
                mode, distance = 1, float(np.linalg.norm(top - origin))
            else:
                ground_distance = -origin[2] / ray[2]
                side_distance = _wall_distance(origin, ray, polygon, platform_height_m)
                mode, distance = (2, side_distance) if side_distance < ground_distance else (0, ground_distance)
            power = np.exp(-2 * radius_squared) * reflectance[mode]
            energy[mode] += power
            sums[mode] += power * distance
    total = float(energy.sum())
    if total == 0:
        return Footprint(False, "U", None, 0.0, 0.0, 0.0)
    strongest = int(np.argmax(energy))
    runner_up = float(np.partition(energy, -2)[-2])
    overlap = bool(np.all(energy[:2] > 0))
    if energy[strongest] > 1.4 * runner_up:
        label = ("G", "P", "S")[strongest]
        reported = sums[strongest] / energy[strongest]
    else:
        label = "U"
        reported = sums.sum() / total
    return Footprint(overlap, label, float(reported), *map(float, energy))

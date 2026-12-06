from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from .filter import Parameters, log_sum_exp, normal_log_density
from .replay import number, ordered_times, read_csv, required


@dataclass(frozen=True)
class CalibrationPass:
    time_s: np.ndarray
    edge_m: np.ndarray
    projected_range_m: np.ndarray
    height_m: np.ndarray
    step_height_m: np.ndarray
    velocity_mps: np.ndarray

    @classmethod
    def read(cls, path: str | Path) -> list[CalibrationPass]:
        groups: dict[str, list] = {}
        for row in read_csv(path):
            pass_id = (row.get("pass_id") or "").strip()
            if not pass_id:
                raise ValueError("Every calibration observation requires pass_id.")
            groups.setdefault(pass_id, []).append(row)
        passes = []
        for name, rows in groups.items():
            time = ordered_times((required(row, "time_s") for row in rows), f"Calibration pass {name}")
            if len(time) < 2:
                raise ValueError(f"Calibration pass {name} requires at least two observations.")
            edge = np.array([required(row, "edge_distance_m") for row in rows])
            reading = np.array([required(row, "projected_range_m") for row in rows])
            height = np.array([required(row, "known_height_m") for row in rows])
            step = np.array([required(row, "step_height_m") for row in rows])
            if np.any(step <= 0) or np.any(reading < 0):
                raise ValueError(f"Invalid step height or projected range in pass {name}.")
            raw_velocity = [number(row, "edge_velocity_mps") for row in rows]
            if all(value is None for value in raw_velocity):
                centered = time - time.mean()
                slope = float(centered @ (edge - edge.mean()) / (centered @ centered))
                velocity = np.full_like(time, slope)
            elif any(value is None for value in raw_velocity):
                raise ValueError(f"Pass {name} needs either all or no edge velocities.")
            else:
                velocity = np.asarray(raw_velocity)
            passes.append(cls(time, edge, reading, height, step, velocity))
        if not passes:
            raise ValueError("Calibration requires at least one pass.")
        return passes


@dataclass(frozen=True)
class CalibrationResult:
    clock_offset_s: float
    edge_offset_m: float
    negative_log_likelihood: float
    profile: list[dict[str, float]]


def _grid(spec: list[float]) -> np.ndarray:
    start, stop, step = spec
    if not all(map(isfinite, spec)) or step <= 0 or stop < start:
        raise ValueError("Invalid calibration grid.")
    count = round((stop - start) / step)
    if not np.isclose(start + count * step, stop):
        raise ValueError("Calibration grid endpoints must be an integer number of intervals apart.")
    return np.linspace(start, stop, count + 1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -x))


def fit(
    settings: Parameters, passes: list[CalibrationPass], return_model: str = "bounded",
    fit_spatial: bool = True, fit_temporal: bool = True,
) -> CalibrationResult:
    if not passes or return_model not in ("uniform", "bounded"):
        raise ValueError("Calibration requires observations and a valid return model.")
    config = settings.calibration
    spatial = _grid(config["offset_grid_m"]) if fit_spatial else np.zeros(1)
    clocks = _grid(config["clock_grid_s"]) if fit_temporal else np.zeros(1)
    scale = float(config["edge_logistic_scale_m"])
    half_width = float(config["mixed_half_width_m"])
    if not isfinite(scale) or not isfinite(half_width) or scale <= 0 or half_width <= 0:
        raise ValueError("Calibration edge scales must be finite and positive.")
    edges = np.concatenate([item.edge_m for item in passes])
    velocities = np.concatenate([item.velocity_mps for item in passes])
    ranges = np.concatenate([item.projected_range_m for item in passes])
    step = np.concatenate([item.step_height_m for item in passes])
    variance = settings.range_sd_m ** 2
    lower, upper = settings.range_support_m
    background = np.where((ranges >= lower) & (ranges <= upper), -np.log(upper - lower), -np.inf)
    fractions = (np.arange(settings.bounded_nodes) + 0.5) / settings.bounded_nodes
    profile = []
    for clock in clocks:
        height = np.concatenate([
            np.interp(item.time_s - clock, item.time_s, item.height_m)
            for item in passes
        ])
        ground = normal_log_density(ranges, height, variance)
        platform = normal_log_density(ranges, height - step, variance)
        mixed = background
        if return_model == "bounded":
            means = height[:, None] - step[:, None] * fractions
            nodes = normal_log_density(ranges[:, None], means, variance)
            bounded = log_sum_exp(nodes, axis=1) - np.log(settings.bounded_nodes)
            mixed = np.logaddexp(
                np.log(settings.background_mass) + background,
                np.log1p(-settings.background_mass) + bounded,
            )
        distance = edges[None, :] - spatial[:, None] - velocities * clock
        p_ground = _sigmoid((-half_width - distance) / scale)
        p_platform = _sigmoid((distance - half_width) / scale)
        p_mixed = np.maximum(0, 1.0 - p_ground - p_platform)
        priors = np.maximum(np.stack((p_ground, p_platform, p_mixed), axis=2), settings.probability_floor)
        priors /= priors.sum(axis=2, keepdims=True)
        predicted = np.stack((ground, platform, mixed), axis=1)
        loss = -log_sum_exp(np.log(priors) + predicted[None, :, :], axis=2).sum(axis=1)
        tied = np.flatnonzero(np.isclose(loss, np.min(loss), rtol=0.0, atol=1e-10))
        index = min(tied, key=lambda i: abs(spatial[i]))
        profile.append({
            "clock_offset_s": float(clock), "edge_offset_m": float(spatial[index]),
            "negative_log_likelihood": float(loss[index]),
        })
    best = min(profile, key=lambda row: (row["negative_log_likelihood"], abs(row["clock_offset_s"])))
    return CalibrationResult(**best, profile=profile)


def information_matrix(signed_velocity_mps: np.ndarray, information_weights: np.ndarray) -> np.ndarray:
    velocity = np.asarray(signed_velocity_mps, dtype=float)
    weights = np.asarray(information_weights, dtype=float)
    if velocity.ndim != 1 or velocity.shape != weights.shape:
        raise ValueError("Velocities and information weights must align.")
    if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Information weights must be finite and nonnegative and velocities must be finite.")
    design = np.column_stack((np.ones_like(velocity), velocity))
    return design.T @ (design * weights[:, None])

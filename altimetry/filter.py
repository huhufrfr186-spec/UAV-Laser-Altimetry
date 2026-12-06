from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import erf, isfinite, log, pi, sqrt
from pathlib import Path

import numpy as np


GROUND, PLATFORM, UNKNOWN = range(3)
MODE_NAMES = ("G", "P", "U")
VARIANTS = ("online", "online-only", "fixed-mr", "fixed", "weak", "reject", "mr")
RETURN_MODELS = ("bounded", "uniform")


@dataclass(frozen=True)
class Parameters:
    motion_sd_m: float
    range_sd_m: float
    initial_height_sd_m: float
    footprint_half_width_m: float
    edge_sd_m: float
    probability_floor: float
    missing_edge_prior: tuple[float, ...]
    transition: tuple[tuple[float, ...], ...]
    offset_grid_m: tuple[float, ...]
    offset_prior_sd_m: float
    zero_offset_mass: float
    initial_motion_range_mass: float
    prior_reversion: float
    likelihood_exponent: float
    range_support_m: tuple[float, float]
    bounded_nodes: int
    background_mass: float
    label_probability: float
    weak_geometry_exponent: float
    reject_innovation_sd: float
    lag_s: float
    motion_errors: dict = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)

    @classmethod
    def read(cls, path: str | Path) -> Parameters:
        with Path(path).open(encoding="utf-8-sig") as stream:
            values = json.load(stream)
        for key in ("missing_edge_prior", "offset_grid_m", "range_support_m"):
            values[key] = tuple(values[key])
        values["transition"] = tuple(tuple(row) for row in values["transition"])
        return cls(**values)

    def __post_init__(self) -> None:
        positive = (
            self.motion_sd_m, self.range_sd_m, self.initial_height_sd_m,
            self.footprint_half_width_m, self.edge_sd_m, self.offset_prior_sd_m,
            self.likelihood_exponent, self.weak_geometry_exponent,
            self.reject_innovation_sd, self.lag_s,
        )
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Noise scales, widths, exponents, and lag must be finite and positive.")
        probabilities = (
            self.probability_floor, self.zero_offset_mass, self.initial_motion_range_mass,
            self.prior_reversion, self.background_mass, self.label_probability,
        )
        if any(not 0 < value < 1 for value in probabilities):
            raise ValueError("Probabilities must lie strictly between zero and one.")
        if self.label_probability <= 0.5 or self.probability_floor >= 1 / 3:
            raise ValueError("Invalid probability floor or pure-label threshold.")
        if self.bounded_nodes < 1 or not isinstance(self.bounded_nodes, int):
            raise ValueError("The bounded likelihood requires a positive integer node count.")
        lower, upper = self.range_support_m
        if not isfinite(lower) or not isfinite(upper) or lower >= upper:
            raise ValueError("The range support needs finite ordered endpoints.")
        if tuple(sorted(set(self.offset_grid_m))) != self.offset_grid_m or 0.0 not in self.offset_grid_m:
            raise ValueError("The offset grid must be unique, increasing, and include zero.")
        if not all(map(isfinite, self.offset_grid_m)):
            raise ValueError("The offset grid must be finite.")
        prior = np.asarray(self.missing_edge_prior)
        matrix = np.asarray(self.transition)
        if prior.shape != (3,) or np.any(prior <= 0) or not np.isclose(prior.sum(), 1):
            raise ValueError("The missing-edge prior requires three positive probabilities summing to one.")
        if matrix.shape != (3, 3) or np.any(matrix <= 0) or not np.allclose(matrix.sum(axis=1), 1):
            raise ValueError("Each of the three transition rows must sum to one.")


def gaussian_edge_prior(distance: float, half_width: float, scale: float) -> np.ndarray:
    """Return the probabilities of the G, P, and U geometric regions."""
    ground = 0.5 * (1 + erf((-half_width - distance) / (sqrt(2) * scale)))
    platform = 0.5 * (1 + erf((distance - half_width) / (sqrt(2) * scale)))
    return np.array([ground, platform, max(0.0, 1 - ground - platform)])


def normal_log_density(observation: float | np.ndarray, mean: np.ndarray, variance: np.ndarray):
    return -0.5 * (np.log(2 * pi * variance) + (observation - mean) ** 2 / variance)


def log_sum_exp(values: np.ndarray, axis=None):
    return np.logaddexp.reduce(values, axis=axis)


@dataclass(frozen=True)
class State:
    weights: np.ndarray
    probabilities: np.ndarray
    heights: np.ndarray
    variances: np.ndarray


@dataclass(frozen=True)
class Estimate:
    height_m: float
    height_sd_m: float
    p_ground: float
    p_platform: float
    p_unknown: float
    label: str
    visual_offset_m: float | None
    motion_range_weight: float


class Altimeter:
    def __init__(
        self,
        parameters: Parameters,
        step_height_m: float,
        variant: str = "online",
        return_model: str = "bounded",
    ) -> None:
        if not isfinite(step_height_m) or step_height_m <= 0:
            raise ValueError("Step height must be finite and positive.")
        if variant not in VARIANTS or return_model not in RETURN_MODELS:
            raise ValueError("Unknown filter variant or return model.")
        self.parameters = parameters
        self.step_height_m = step_height_m
        self.variant = variant
        self.return_model = return_model
        self.transition = np.asarray(parameters.transition)
        self.background_prior = np.asarray(parameters.missing_edge_prior)
        self.offsets = np.array(parameters.offset_grid_m if variant in ("online", "online-only") else [0.0])
        if variant == "mr":
            self.offsets = np.empty(0)
        self.uses_motion_range = variant in ("online", "fixed-mr", "mr")
        self.initial_weights = self._prior_weights()
        self.elevations, self.component_log_prior, self.background = self._return_components()

    def _prior_weights(self) -> np.ndarray:
        if self.variant == "mr":
            return np.ones(1)
        settings = self.parameters
        gaussian = np.exp(-0.5 * (self.offsets / settings.offset_prior_sd_m) ** 2)
        weights = (1 - settings.zero_offset_mass) * gaussian / gaussian.sum()
        weights[self.offsets == 0.0] += settings.zero_offset_mass
        if self.uses_motion_range:
            mass = settings.initial_motion_range_mass
            return np.append((1 - mass) * weights, mass)
        return weights

    def _return_components(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        settings = self.parameters
        nodes = settings.bounded_nodes if self.return_model == "bounded" else 0
        elevations = np.zeros((3, nodes + 1))
        elevations[PLATFORM, 0] = self.step_height_m
        probabilities = np.zeros_like(elevations)
        probabilities[GROUND, 0] = probabilities[PLATFORM, 0] = 1.0
        background = np.zeros_like(elevations, dtype=bool)
        background[UNKNOWN, -1] = True
        if nodes:
            elevations[UNKNOWN, :nodes] = self.step_height_m * (np.arange(nodes) + 0.5) / nodes
            probabilities[UNKNOWN, :nodes] = (1 - settings.background_mass) / nodes
            probabilities[UNKNOWN, -1] = settings.background_mass
        else:
            probabilities[UNKNOWN, -1] = 1.0
        log_prior = np.full_like(probabilities, -np.inf)
        np.log(probabilities, where=probabilities > 0, out=log_prior)
        return elevations, log_prior, background

    def initial_state(self, height_m: float, mode_prior=None) -> State:
        if not isfinite(height_m):
            raise ValueError("Initial height must be finite.")
        probabilities = self.background_prior if mode_prior is None else np.asarray(mode_prior, dtype=float)
        if probabilities.shape != (3,) or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1):
            raise ValueError("Initial mode probabilities must sum to one and be nonnegative.")
        shape = (len(self.initial_weights), 3)
        return State(
            self.initial_weights.copy(),
            np.broadcast_to(probabilities, shape).copy(),
            np.full(shape, height_m),
            np.full(shape, self.parameters.initial_height_sd_m ** 2),
        )

    @staticmethod
    def propagate(state: State, height_increment_m: float, process_variance_m2: float) -> State:
        if not isfinite(height_increment_m) or not isfinite(process_variance_m2) or process_variance_m2 < 0:
            raise ValueError("Invalid height increment or process variance.")
        return State(
            state.weights, state.probabilities,
            state.heights + height_increment_m, state.variances + process_variance_m2,
        )

    def _geometric_weights(self, edge_distance: float | None) -> np.ndarray:
        settings = self.parameters
        if edge_distance is None:
            geometry = np.tile(self.background_prior, (len(self.offsets), 1))
        else:
            geometry = np.array([
                gaussian_edge_prior(edge_distance - offset, settings.footprint_half_width_m, settings.edge_sd_m)
                for offset in self.offsets
            ]).reshape(-1, 3)
            geometry = np.maximum(geometry, settings.probability_floor)
        if self.variant == "weak":
            geometry = geometry ** settings.weak_geometry_exponent
        if self.uses_motion_range:
            geometry = np.vstack((geometry, np.ones(3)))
        return geometry

    def update(self, state: State, projected_range_m: float, edge_distance_m: float | None) -> State:
        if not isfinite(projected_range_m) or projected_range_m < 0:
            raise ValueError("Projected range must be finite and nonnegative.")
        if edge_distance_m is not None and not isfinite(edge_distance_m):
            raise ValueError("Edge distance must be finite or absent.")
        settings = self.parameters
        geometry = self._geometric_weights(edge_distance_m)
        transitions = state.probabilities[:, :, None] * self.transition[None, :, :] * geometry[:, None, :]
        transitions /= transitions.sum(axis=(1, 2), keepdims=True)
        means = state.heights[:, :, None, None]
        variances = state.variances[:, :, None, None]
        prediction_variance = variances + settings.range_sd_m ** 2
        innovation = projected_range_m + self.elevations[None, None, :, :] - means
        gain = variances / prediction_variance
        posterior_means = np.where(self.background, means, means + gain * innovation)
        posterior_variances = np.broadcast_to(
            np.where(self.background, variances, variances * (settings.range_sd_m ** 2) / prediction_variance),
            posterior_means.shape,
        )
        gaussian = normal_log_density(innovation, np.zeros_like(innovation), prediction_variance)
        lower, upper = settings.range_support_m
        background_log_density = -log(upper - lower) if lower <= projected_range_m <= upper else -np.inf
        log_density = np.where(self.background, background_log_density, gaussian)
        log_transitions = np.full_like(transitions, -np.inf)
        np.log(transitions, where=transitions > 0, out=log_transitions)
        log_joint = log_transitions[:, :, :, None] + self.component_log_prior + log_density

        if self.variant == "reject":
            prediction = transitions[0].sum(axis=0)
            pure = int(np.argmax(prediction[:2]))
            incoming = transitions[0, :, pure] / prediction[pure]
            residual = float(incoming @ innovation[0, :, pure, 0])
            accepted = (
                prediction[pure] >= settings.label_probability
                and abs(residual) <= settings.reject_innovation_sd * settings.range_sd_m
            )
            if accepted:
                log_joint[:, :, np.arange(3) != pure, :] = -np.inf
            else:
                return state

        by_mode = log_sum_exp(log_sum_exp(log_joint, axis=3), axis=1)
        evidence = log_sum_exp(by_mode, axis=1)
        probabilities = np.exp(by_mode - evidence[:, None])
        conditional_log = np.full_like(log_joint, -np.inf)
        np.subtract(
            log_joint, by_mode[:, None, :, None], where=np.isfinite(by_mode[:, None, :, None]),
            out=conditional_log,
        )
        conditional = np.exp(conditional_log)
        heights = np.sum(conditional * posterior_means, axis=(1, 3))
        deviations = posterior_means - heights[:, None, :, None]
        posterior_variance = np.sum(conditional * (posterior_variances + deviations ** 2), axis=(1, 3))
        heights = np.where(probabilities > 0, heights, state.heights)
        posterior_variance = np.where(probabilities > 0, posterior_variance, state.variances)

        prior = (1 - settings.prior_reversion) * state.weights + settings.prior_reversion * self.initial_weights
        log_weights = np.log(prior) + settings.likelihood_exponent * evidence
        weights = np.exp(log_weights - log_sum_exp(log_weights))
        return State(weights, probabilities, heights, posterior_variance)

    def estimate(self, state: State) -> Estimate:
        weights = state.weights
        joint = weights[:, None] * state.probabilities
        height = float(np.sum(joint * state.heights))
        variance = float(np.sum(joint * (state.variances + (state.heights - height) ** 2)))
        probabilities = joint.sum(axis=0)
        pure = int(np.argmax(probabilities[:2]))
        label = MODE_NAMES[pure] if probabilities[pure] >= self.parameters.label_probability else "U"
        visual = weights[:len(self.offsets)]
        offset = float(visual @ self.offsets / visual.sum()) if visual.sum() else None
        return Estimate(
            height, sqrt(max(0, variance)), *map(float, probabilities), label, offset,
            float(weights[-1]) if self.uses_motion_range else 0.0,
        )

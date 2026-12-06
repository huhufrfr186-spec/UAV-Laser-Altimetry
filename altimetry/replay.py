from __future__ import annotations

import csv
from bisect import bisect_left
from dataclasses import asdict, dataclass
from math import cos, isfinite, pi
from pathlib import Path
from typing import Iterable

import numpy as np

from .filter import Altimeter, Estimate, State


TIME_TOLERANCE = 1e-9


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing or duplicate CSV column names.")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{path}: some rows contain more cells than the header.")
    return rows


def write_csv(path: str | Path, rows: Iterable[dict], fields: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(fields))
        writer.writeheader()
        writer.writerows(rows)


def number(row: dict, field: str, default=None) -> float | None:
    value = row.get(field)
    if value is None or str(value).strip() == "":
        return default
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{field} must be finite.")
    return result


def required(row: dict, field: str) -> float:
    result = number(row, field)
    if result is None:
        raise ValueError(f"Missing {field}.")
    return result


def ordered_times(values: Iterable[float], name: str) -> np.ndarray:
    times = np.asarray(list(values), dtype=float)
    if times.size == 0 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= TIME_TOLERANCE):
        raise ValueError(f"{name} requires finite and strictly increasing timestamps.")
    return times


@dataclass(frozen=True)
class Motion:
    times: np.ndarray
    cumulative_height: np.ndarray
    cumulative_variance: np.ndarray
    tilts: np.ndarray | None

    @classmethod
    def read(cls, path: str | Path, variance_m2: float) -> Motion:
        rows = read_csv(path)
        times = ordered_times((required(row, "time_s") for row in rows), "Motion")
        height = np.array([required(row, "delta_z_m") for row in rows])
        variances = np.array([number(row, "variance_m2", variance_m2) for row in rows])
        if height[0] != 0 or number(rows[0], "variance_m2", 0.0) != 0:
            raise ValueError("The first motion knot requires zero increment and variance.")
        variances[0] = 0
        if np.any(variances < 0):
            raise ValueError("Motion variances must be nonnegative.")
        tilt_values = [number(row, "tilt_rad") for row in rows]
        tilts = None
        if any(value is not None for value in tilt_values):
            if any(value is None or not 0 <= value < pi / 2 for value in tilt_values):
                raise ValueError("Supply a downward beam tilt in radians at every motion knot.")
            tilts = np.array(tilt_values)
        return cls(times, np.cumsum(height), np.cumsum(variances), tilts)

    def _check_time(self, time_s: float) -> None:
        if time_s < self.times[0] - TIME_TOLERANCE or time_s > self.times[-1] + TIME_TOLERANCE:
            raise ValueError(f"Timestamp {time_s:g} s lies outside the motion series.")

    def between(self, start_s: float, end_s: float) -> tuple[float, float]:
        self._check_time(start_s)
        self._check_time(end_s)
        if end_s < start_s - TIME_TOLERANCE:
            raise ValueError("Motion increments require an ordered interval.")
        if end_s <= start_s:
            return 0.0, 0.0
        interval = (start_s, end_s)
        z = np.interp(interval, self.times, self.cumulative_height)
        variance = np.interp(interval, self.times, self.cumulative_variance)
        return float(z[1] - z[0]), float(variance[1] - variance[0])

    def tilt_at(self, time_s: float) -> float:
        self._check_time(time_s)
        if self.tilts is None:
            raise ValueError("A slant-range packet needs tilt_rad in the motion series or packet.")
        return float(np.interp(time_s, self.times, self.tilts))

    def with_increment_error(self, sample_sd_m: float, increment_bias_sd_m: float, rng: np.random.Generator) -> Motion:
        if any(not isfinite(value) or value < 0 for value in (sample_sd_m, increment_bias_sd_m)):
            raise ValueError("Motion error deviations must be finite and nonnegative.")
        bias = rng.normal(0, increment_bias_sd_m)
        error = rng.normal(0, sample_sd_m, len(self.times) - 1) + bias
        return Motion(
            self.times, self.cumulative_height + np.r_[0.0, np.cumsum(error)],
            self.cumulative_variance, self.tilts,
        )


@dataclass(frozen=True)
class Vision:
    times: np.ndarray
    distances: tuple[float | None, ...]

    @classmethod
    def read(cls, path: str | Path) -> Vision:
        rows = read_csv(path)
        times = ordered_times((required(row, "time_s") for row in rows), "Vision")
        return cls(times, tuple(number(row, "edge_distance_m") for row in rows))

    def at(self, time_s: float, available_until_s: float) -> float | None:
        i = int(np.searchsorted(self.times, time_s - TIME_TOLERANCE))
        if i < len(self.times) and self.times[i] > available_until_s + TIME_TOLERANCE:
            return None
        if i < len(self.times) and abs(self.times[i] - time_s) <= TIME_TOLERANCE:
            return self.distances[i]
        if i == 0 or i == len(self.times):
            return None
        left, right = self.distances[i - 1], self.distances[i]
        if left is None or right is None:
            return None
        fraction = (time_s - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        return float(left + fraction * (right - left))


@dataclass(frozen=True)
class RangePacket:
    sample_time_s: float
    arrival_time_s: float
    projected_range_m: float | None = None
    slant_range_m: float | None = None
    tilt_rad: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.sample_time_s) or not isfinite(self.arrival_time_s):
            raise ValueError("Packet timestamps must be finite.")
        if (self.projected_range_m is None) == (self.slant_range_m is None):
            raise ValueError("Each range packet requires exactly one range representation.")
        value = self.slant_range_m if self.projected_range_m is None else self.projected_range_m
        if not isfinite(value) or value < 0:
            raise ValueError("Range must be finite and nonnegative.")
        if self.tilt_rad is not None and not 0 <= self.tilt_rad < pi / 2:
            raise ValueError("Beam tilt must lie in [0, pi/2).")

    @classmethod
    def read(cls, path: str | Path) -> list[RangePacket]:
        result = []
        for row in read_csv(path):
            sample_time = required(row, "sample_time_s")
            result.append(cls(
                sample_time, number(row, "arrival_time_s", sample_time),
                number(row, "projected_range_m"), number(row, "slant_range_m"),
                number(row, "tilt_rad"),
            ))
        return result

    def projected(self, motion: Motion, time_s: float, range_bias_m: float) -> float:
        if self.projected_range_m is not None:
            return self.projected_range_m
        tilt = self.tilt_rad if self.tilt_rad is not None else motion.tilt_at(time_s)
        if self.slant_range_m < range_bias_m:
            raise ValueError("Range bias exceeds the measured slant range.")
        return (self.slant_range_m - range_bias_m) * cos(tilt)


@dataclass(frozen=True)
class ReplayResult:
    times: np.ndarray
    estimates: tuple[Estimate, ...]
    processed_packets: int
    expired_packets: int
    pending_packets: int

    def save(self, path: str | Path) -> None:
        fields = ("time_s", *Estimate.__dataclass_fields__)
        rows = ({"time_s": time, **asdict(estimate)} for time, estimate in zip(self.times, self.estimates))
        write_csv(path, rows, fields)


@dataclass(frozen=True)
class Event:
    time_s: float
    projected_range_m: float
    edge_distance_m: float | None


def replay(
    altimeter: Altimeter,
    motion: Motion,
    packets: Iterable[RangePacket],
    initial_height_m: float,
    *,
    initial_mode_prior: Iterable[float] | None = None,
    vision: Vision | None = None,
    output_times: Iterable[float] | None = None,
    update_time: str = "sample",
    clock_offset_s: float = 0.0,
    edge_offset_m: float = 0.0,
    range_bias_m: float = 0.0,
) -> ReplayResult:
    if update_time not in ("sample", "arrival"):
        raise ValueError("Update time must be sample or arrival.")
    if not all(map(isfinite, (clock_offset_s, edge_offset_m, range_bias_m))):
        raise ValueError("Calibration offsets must be finite.")
    times = motion.times if output_times is None else ordered_times(output_times, "Output")
    motion._check_time(float(times[0]))
    motion._check_time(float(times[-1]))
    positions = np.searchsorted(motion.times, times - TIME_TOLERANCE)
    if np.any(positions == len(motion.times)) or np.any(abs(motion.times[positions] - times) > TIME_TOLERANCE):
        raise ValueError("Output timestamps must be motion knots.")
    start_time = float(motion.times[0])
    first = altimeter.initial_state(initial_height_m, initial_mode_prior)
    base_time, base_state = start_time, first
    arrivals = sorted(enumerate(packets), key=lambda item: (item[1].arrival_time_s, item[0]))
    keys: list[tuple[float, int]] = []
    history: list[Event] = []
    states: list[State] = []
    estimates = []
    cursor = expired = processed = 0
    lag = altimeter.parameters.lag_s

    for output_time in times:
        dirty = len(history)
        while cursor < len(arrivals) and arrivals[cursor][1].arrival_time_s <= output_time + TIME_TOLERANCE:
            sequence, packet = arrivals[cursor]
            cursor += 1
            source_time = packet.sample_time_s - clock_offset_s
            if source_time > packet.arrival_time_s + TIME_TOLERANCE:
                raise ValueError("A corrected sample timestamp is later than packet arrival.")
            time = source_time if update_time == "sample" else packet.arrival_time_s
            if (
                time < base_time - TIME_TOLERANCE
                or source_time < start_time - TIME_TOLERANCE
                or (update_time == "sample" and packet.arrival_time_s - time > lag + TIME_TOLERANCE)
            ):
                expired += 1
                continue
            edge = vision.at(time, output_time) if vision is not None else None
            if edge is not None:
                edge -= edge_offset_m
            projected = packet.projected(motion, source_time, range_bias_m)
            key = (time, sequence)
            index = bisect_left(keys, key)
            keys.insert(index, key)
            history.insert(index, Event(time, projected, edge))
            dirty = min(dirty, index)
            processed += 1

        del states[dirty:]
        time, state = (history[dirty - 1].time_s, states[-1]) if dirty else (base_time, base_state)
        for event in history[dirty:]:
            predicted = altimeter.propagate(state, *motion.between(time, event.time_s))
            state = altimeter.update(predicted, event.projected_range_m, event.edge_distance_m)
            states.append(state)
            time = event.time_s
        output_state = altimeter.propagate(state, *motion.between(time, output_time))
        estimates.append(altimeter.estimate(output_state))

        cutoff = bisect_left(keys, (output_time - lag - TIME_TOLERANCE, -1))
        if cutoff:
            base_time, base_state = history[cutoff - 1].time_s, states[cutoff - 1]
            del keys[:cutoff]
            del history[:cutoff]
            del states[:cutoff]

    return ReplayResult(times, tuple(estimates), processed, expired, len(arrivals) - cursor)

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from .replay import TIME_TOLERANCE, number, ordered_times, read_csv, required, write_csv


@dataclass(frozen=True)
class Sample:
    trajectory: str
    condition: str
    role: str
    time_s: float
    reference_height_m: float
    height_m: float
    return_label: str
    label: str
    footprint_overlap: bool
    scored: bool
    visual_offset_m: float | None = None
    motion_range_weight: float | None = None
    reference_visual_offset_m: float | None = None

    @property
    def key(self) -> tuple[str, str, float]:
        return self.condition, self.trajectory, self.time_s


@dataclass(frozen=True)
class Switch:
    from_label: str
    to_label: str
    onset_s: float
    confirmation_s: float


def _boolean(value) -> bool:
    normalized = str(value).strip().lower()
    if normalized in ("1", "true"):
        return True
    if normalized in ("0", "false"):
        return False
    raise ValueError(f"Invalid Boolean value {value!r}.")


def switch_events(times, labels, consecutive: int = 3, initial_surface: str | None = None) -> list[Switch]:
    stable, candidate = initial_surface, None
    count = 0
    events = []
    for time, label in zip(times, labels):
        if label not in ("G", "P"):
            candidate = None
            count = 0
            continue
        if candidate != label:
            candidate, count, onset = label, 0, float(time)
        count += 1
        if count != consecutive or stable == label:
            continue
        if stable is not None:
            events.append(Switch(stable, label, onset, float(time)))
        stable = label
    return events


def _event_statistics(rows: list[Sample]) -> dict:
    scored_times = {row.time_s for row in rows if row.scored}
    times = [row.time_s for row in rows]
    initial = "G" if rows[0].role in ("crossing", "descent") else None
    truth = switch_events(times, (row.return_label for row in rows), initial_surface=initial)
    estimate = switch_events(times, (row.label for row in rows), initial_surface=initial)
    crossings = [event for event in truth if event.to_label == "P" and event.confirmation_s in scored_times]
    false_alarm = rows[0].role == "descent" and any(
        event.to_label == "P" and event.confirmation_s in scored_times for event in estimate
    )
    confirmations, onsets = 0, []
    used_confirmation: set[int] = set()
    used_onset: set[int] = set()
    scored_end = max(scored_times, default=-np.inf)
    onset_trials = 0
    for true_event in truth:
        direction = (true_event.from_label, true_event.to_label)
        matching = [(i, event) for i, event in enumerate(estimate) if (event.from_label, event.to_label) == direction]
        if true_event in crossings:
            for i, event in matching:
                delay = event.confirmation_s - true_event.confirmation_s
                if i not in used_confirmation and -0.10 - TIME_TOLERANCE <= delay <= 0.50 + TIME_TOLERANCE:
                    used_confirmation.add(i)
                    confirmations += 1
                    break
        if true_event.onset_s not in scored_times or true_event.onset_s + 0.5 > scored_end + TIME_TOLERANCE:
            continue
        onset_trials += 1
        for i, event in matching:
            delay = event.onset_s - true_event.onset_s
            if i not in used_onset and -TIME_TOLERANCE <= delay <= 0.50 + TIME_TOLERANCE:
                used_onset.add(i)
                onsets.append(max(0.0, delay))
                break
    return {
        "crossing_events": len(crossings), "crossing_hits": confirmations, "descent_false_alarm": false_alarm,
        "descent_trial": rows[0].role == "descent" and bool(scored_times), "onset_trials": onset_trials,
        "onset_delays_s": onsets,
    }


def read_truth(path: str | Path) -> list[dict]:
    rows = read_csv(path)
    ordered_times((required(row, "time_s") for row in rows), "Truth")
    result = []
    for row in rows:
        label = (row.get("return_label") or "").strip().upper()
        if label not in ("", "G", "P", "U", "S"):
            raise ValueError(f"Invalid reference return label {label!r}.")
        result.append({
            "time_s": required(row, "time_s"),
            "height_m": required(row, "height_m"),
            "return_label": label,
            "footprint_overlap": _boolean(row.get("footprint_overlap") or "0"),
        })
    return result


def crossing_window(truth: list[dict], lower_s: float, upper_s: float, padding_s: float):
    overlap = [row["time_s"] for row in truth if row["footprint_overlap"]]
    if not overlap:
        return None
    interval = max(lower_s, overlap[0] - padding_s), min(upper_s, overlap[-1] + padding_s)
    return interval if interval[0] <= interval[1] else None


def align(
    trajectory: str, condition: str, role: str, estimates: list[dict], truth: list[dict],
    start_s: float, end_s: float, window: str = "full", reference_visual_offset_m: float | None = None,
) -> list[Sample]:
    times = ordered_times((required(row, "time_s") for row in estimates), "Estimates")
    samples = []
    for row in truth:
        time = row["time_s"]
        position = int(np.searchsorted(times, time - TIME_TOLERANCE))
        if position == len(times) or abs(times[position] - time) > TIME_TOLERANCE:
            raise ValueError(f"Missing estimate for {trajectory} at {time:g} s.")
        estimate = estimates[position]
        score = start_s - TIME_TOLERANCE <= time <= end_s + TIME_TOLERANCE
        if window == "overlap":
            score = score and row["footprint_overlap"]
        if estimate["label"] not in ("G", "P", "U"):
            raise ValueError(f"Invalid estimated return label at {time:g} s.")
        samples.append(Sample(
            trajectory, condition, role, time, row["height_m"], required(estimate, "height_m"),
            row["return_label"], estimate["label"], row["footprint_overlap"], score,
            number(estimate, "visual_offset_m"), number(estimate, "motion_range_weight"), reference_visual_offset_m,
        ))
    return samples


def save_samples(path: str | Path, samples: list[Sample]) -> None:
    write_csv(path, (asdict(row) for row in samples), Sample.__dataclass_fields__)


def read_samples(path: str | Path) -> list[Sample]:
    rows = [Sample(
        row["trajectory"], row["condition"], row["role"], required(row, "time_s"),
        required(row, "reference_height_m"), required(row, "height_m"), row["return_label"],
        row["label"], _boolean(row["footprint_overlap"]), _boolean(row["scored"]),
        number(row, "visual_offset_m"), number(row, "motion_range_weight"), number(row, "reference_visual_offset_m"),
    ) for row in read_csv(path)]
    if len({row.key for row in rows}) != len(rows):
        raise ValueError("Scored sample keys must be unique.")
    return rows


def _heights(errors: np.ndarray) -> dict:
    return {
        "frames": len(errors),
        "rmse_cm": float(100 * np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
        "p95_cm": float(100 * np.quantile(np.abs(errors), 0.95)) if len(errors) else None,
    }


def _scores(rows: list[Sample]) -> dict:
    rows = [row for row in rows if row.scored]
    errors = np.array([row.height_m - row.reference_height_m for row in rows])
    pure = lambda label: label in ("G", "P")
    pure_truth = [row for row in rows if pure(row.return_label)]
    mixed_truth = [row for row in rows if row.return_label in ("U", "S")]
    pure_decisions = [row for row in pure_truth if pure(row.label)]
    mixed_decisions = sum(pure(row.label) for row in mixed_truth)
    incorrect = sum(row.label != row.return_label for row in pure_decisions)
    pure_labels = sum(pure(row.label) for row in rows)
    return {
        **_heights(errors),
        "pure_labels": pure_labels,
        "label_coverage": pure_labels / len(rows) if rows else None,
        "pure_truth_frames": len(pure_truth),
        "pure_truth_pure_labels": len(pure_decisions),
        "pure_truth_wrong_labels": incorrect,
        "mixed_truth_frames": len(mixed_truth),
        "mixed_truth_pure_labels": mixed_decisions,
        "pure_truth_label_coverage": len(pure_decisions) / len(pure_truth) if pure_truth else None,
        "incorrect_among_pure_labels_on_pure_truth": incorrect / len(pure_decisions) if pure_decisions else None,
        "mixed_truth_pure_label_rate": mixed_decisions / len(mixed_truth) if mixed_truth else None,
    }


def summarize(samples: list[Sample], terminal_time_s: float = 4.5) -> dict:
    conditions: dict[str, list[Sample]] = defaultdict(list)
    for row in samples:
        conditions[row.condition].append(row)
    report = {}
    for condition, rows in conditions.items():
        trajectories: dict[str, list[Sample]] = defaultdict(list)
        for row in rows:
            trajectories[row.trajectory].append(row)
        event_stats = [_event_statistics(sorted(group, key=lambda row: row.time_s)) for group in trajectories.values()]
        delays = [delay for group in event_stats for delay in group["onset_delays_s"]]
        overlap_rows = [row for row in rows if row.footprint_overlap]
        terminal = [row for row in rows if abs(row.time_s - terminal_time_s) <= TIME_TOLERANCE]
        offset_errors = [
            100 * abs(row.visual_offset_m - row.reference_visual_offset_m)
            for row in terminal if row.visual_offset_m is not None and row.reference_visual_offset_m is not None
        ]
        branch_weights = [row.motion_range_weight for row in terminal if row.motion_range_weight is not None]
        report[condition] = {
            "all_scored": _scores(rows),
            "footprint_overlap": _scores(overlap_rows),
            "pure_returns_in_overlap": _scores([row for row in overlap_rows if row.return_label in ("G", "P")]),
            "mixed_or_side_returns_in_overlap": _scores([row for row in overlap_rows if row.return_label in ("U", "S")]),
            "by_maneuver": {role: _scores([row for row in rows if row.role == role]) for role in sorted({r.role for r in rows})},
            "crossing_events": sum(group["crossing_events"] for group in event_stats),
            "crossing_hits": sum(group["crossing_hits"] for group in event_stats),
            "descent_false_alarms": sum(group["descent_false_alarm"] for group in event_stats),
            "descent_trials": sum(group["descent_trial"] for group in event_stats),
            "onset_trials": sum(group["onset_trials"] for group in event_stats),
            "onset_matches": len(delays),
            "median_onset_delay_s": float(np.median(delays)) if delays else None,
            "terminal_time_s": terminal_time_s,
            "terminal_offset_mae_cm": float(np.mean(offset_errors)) if offset_errors else None,
            "terminal_offset_trajectories": len(offset_errors),
            "terminal_mean_motion_range_weight": float(np.mean(branch_weights)) if branch_weights else None,
        }
    return report


def paired_effects(arms: dict[str, list[Sample]], weights: dict[str, float], seed: int, draws: int) -> dict:
    if arms.keys() != weights.keys() or not arms or draws < 1:
        raise ValueError("Provide one contrast coefficient per arm and at least one bootstrap draw.")
    scored = {name: {row.key: row for row in rows if row.scored} for name, rows in arms.items()}
    reference = next(iter(scored.values()))
    if not reference or any(arm.keys() != reference.keys() for arm in scored.values()):
        raise ValueError("Arms must have the same nonempty scored frame set.")
    trajectories: dict[tuple[str, str, str], list[tuple[str, str, float]]] = defaultdict(list)
    for key, row in reference.items():
        if any(
            arm[key].role != row.role or not np.isclose(arm[key].reference_height_m, row.reference_height_m, rtol=0, atol=1e-9)
            or arm[key].return_label != row.return_label or arm[key].footprint_overlap != row.footprint_overlap
            for arm in scored.values()
        ):
            raise ValueError(f"Ground truth differs across arms at {key}.")
        trajectories[row.condition, row.role, row.trajectory].append(key)

    contrasts: dict[tuple[str, str], list[float]] = defaultdict(list)
    pooled: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (condition, role, _), keys in sorted(trajectories.items()):
        effect = 0.0
        for name, arm in scored.items():
            squared = [(100 * (arm[key].height_m - reference[key].reference_height_m)) ** 2 for key in keys]
            effect += weights[name] * sqrt(float(np.mean(squared)))
            pooled[condition, role][name].extend(squared)
        contrasts[condition, role].append(effect)

    report: dict[str, dict] = defaultdict(dict)
    rng = np.random.default_rng(seed)
    for (condition, role), differences in contrasts.items():
        values = np.asarray(differences)
        draws_per_batch = max(1, 1_000_000 // len(values))
        means = []
        for start in range(0, draws, draws_per_batch):
            size = min(draws_per_batch, draws - start)
            indexes = rng.integers(len(values), size=(size, len(values)))
            means.append(values[indexes].mean(axis=1))
        report[condition][role] = {
            "trajectories": len(values),
            "paired_mean_cm": float(values.mean()),
            "ci95_cm": np.quantile(np.concatenate(means), [0.025, 0.975]).tolist(),
            "pooled_rmse_by_arm_cm": {
                name: sqrt(float(np.mean(errors))) for name, errors in pooled[condition, role].items()
            },
        }
    return dict(report)

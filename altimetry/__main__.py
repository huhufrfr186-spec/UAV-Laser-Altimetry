from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path

import numpy as np

from . import calibration, evaluate
from .filter import Altimeter, Parameters, RETURN_MODELS, VARIANTS
from .geometry import extract_edges
from .replay import Motion, RangePacket, Vision, read_csv, replay, required


SETTINGS = Path(__file__).resolve().parent.parent / "configs" / "altimetry.json"


def read_json(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path: Path, result) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_record(path, settings):
    if not path.is_dir():
        raise ValueError(f"Record directory does not exist: {path}")
    motion = Motion.read(path / "motion.csv", settings.motion_sd_m ** 2)
    packets = RangePacket.read(path / "range.csv")
    vision_path = path / "vision.csv"
    vision = Vision.read(vision_path) if vision_path.is_file() else None
    output_path = path / "outputs.csv"
    outputs = [required(row, "time_s") for row in read_csv(output_path)] if output_path.is_file() else None
    return motion, packets, vision, outputs


def offsets(path, terms, edge_offset_m=0, clock_offset_s=0):
    if path is not None:
        result = read_json(path)
        if terms in ("both", "spatial"):
            edge_offset_m += result["edge_offset_m"]
        if terms in ("both", "temporal"):
            clock_offset_s += result["clock_offset_s"]
    return edge_offset_m, clock_offset_s


def perturb_record(record, settings, trajectory, seed, motion, packets, vision):
    error_name = record.get("motion_error")
    if error_name:
        error = settings.motion_errors[error_name]
        key = hashlib.sha256(f"{seed}\0{trajectory}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(key[:16], "little"))
        motion = motion.with_increment_error(error["sample_sd_m"], error["increment_bias_sd_m"], rng)
    bias = record.get("vision_bias_m", 0)
    delay = record.get("additional_packet_delay_s", 0)
    if not isfinite(bias) or not isfinite(delay) or delay < 0:
        raise ValueError("Visual bias must be finite, and additional packet delay finite and nonnegative.")
    if bias and vision is not None:
        vision = Vision(vision.times, tuple(None if value is None else value + bias for value in vision.distances))
    if delay:
        packets = [replace(packet, arrival_time_s=packet.arrival_time_s + delay) for packet in packets]
    return motion, packets, vision


def run_record(args):
    settings = Parameters.read(args.config)
    motion, packets, vision, outputs = read_record(args.record, settings)
    altimeter = Altimeter(settings, args.step_height_m, args.variant, args.return_model)
    edge, clock = offsets(args.calibration, args.calibration_terms, args.edge_offset_m, args.clock_offset_s)
    result = replay(
        altimeter, motion, packets, args.initial_height_m, initial_mode_prior=args.initial_mode_prior,
        vision=vision, output_times=outputs, update_time=args.update_time, clock_offset_s=clock,
        edge_offset_m=edge, range_bias_m=args.range_bias_m,
    )
    result.save(args.output)
    print(f"{len(result.times)} outputs, {result.processed_packets} packets processed, "
          f"{result.expired_packets} expired, {result.pending_packets} pending.")


def run_calibration(args):
    settings = Parameters.read(args.config)
    result = calibration.fit(
        settings, calibration.CalibrationPass.read(args.input), args.return_model,
        fit_spatial=args.mode in ("joint", "spatial"), fit_temporal=args.mode in ("joint", "temporal"),
    )
    write_json(args.output, asdict(result))


def run_evaluation(args):
    truth = evaluate.read_truth(args.truth)
    bounds = args.start_s, args.end_s
    if args.window == "crossing":
        bounds = evaluate.crossing_window(truth, *bounds, args.padding_s)
        if bounds is None:
            raise ValueError("The requested crossing window contains no scored overlap.")
    samples = evaluate.align(
        args.trajectory, args.condition, args.role, read_csv(args.estimates), truth, *bounds, args.window,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate.save_samples(args.output / "samples.csv", samples)
    write_json(args.output / "metrics.json", evaluate.summarize(samples, args.end_s))


def run_batch(args):
    settings = Parameters.read(args.config)
    manifest = read_json(args.manifest)
    records = manifest["records"]
    if not records:
        raise ValueError("The manifest has no records.")
    root = args.manifest.parent
    keys = [(record.get("condition", "default"), record["id"]) for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Trajectory IDs must be unique within each condition.")
    loaded = []
    pair_bounds = {}
    pair_roles: dict[tuple[str, str], set[str]] = {}
    for record, (condition, trajectory) in zip(records, keys):
        directory = root / record["path"]
        truth = evaluate.read_truth(directory / "truth.csv")
        role = record.get("role", "crossing")
        if role not in ("crossing", "descent", "other"):
            raise ValueError(f"Unknown maneuver for {trajectory}.")
        if args.window == "matched":
            pair = (condition, record["pair_id"])
            roles = pair_roles.setdefault(pair, set())
            if role not in ("crossing", "descent") or role in roles:
                raise ValueError(f"Pair {pair} needs one crossing and one descent.")
            roles.add(role)
            if role == "crossing":
                bounds = evaluate.crossing_window(truth, args.start_s, args.end_s, args.padding_s)
                if bounds is None:
                    raise ValueError(f"No scored overlap for crossing trajectory {trajectory}.")
                pair_bounds[pair] = bounds
        loaded.append((directory, truth, record, trajectory, condition, role))
    if any(roles != {"crossing", "descent"} for roles in pair_roles.values()):
        raise ValueError("Every matched pair requires both maneuvers.")

    for variant in dict.fromkeys(args.variant or ("online", "fixed", "mr")):
        samples = []
        for directory, truth, record, trajectory, condition, role in loaded:
            motion, packets, vision, outputs = read_record(directory, settings)
            motion, packets, vision = perturb_record(record, settings, trajectory, args.seed, motion, packets, vision)
            model = Altimeter(settings, record["step_height_m"], variant, args.return_model)
            correction = record.get("calibration")
            path = root / correction if correction else None
            edge, clock = offsets(
                path, args.calibration_terms, record.get("edge_offset_m", 0), record.get("clock_offset_s", 0),
            )
            result = replay(
                model, motion, packets, record["initial_height_m"], initial_mode_prior=record.get("initial_mode_prior"),
                vision=vision, output_times=outputs, update_time=args.update_time, clock_offset_s=clock,
                edge_offset_m=edge, range_bias_m=record.get("range_bias_m", 0),
            )
            estimates = [{"time_s": time, **asdict(value)} for time, value in zip(result.times, result.estimates)]
            bounds = args.start_s, args.end_s
            if args.window == "matched":
                bounds = pair_bounds[condition, record["pair_id"]]
            elif args.window == "crossing":
                bounds = evaluate.crossing_window(truth, *bounds, args.padding_s)
                if bounds is None:
                    continue
            reference_offset = record.get("reference_edge_offset_m", record.get("vision_bias_m"))
            samples.extend(evaluate.align(
                trajectory, condition, role, estimates, truth, *bounds,
                "full" if args.window == "matched" else args.window,
                None if reference_offset is None else reference_offset - edge,
            ))
        if not any(row.scored for row in samples):
            raise ValueError("There are no samples in the requested scoring windows.")
        output = args.output / variant
        evaluate.save_samples(output / "samples.csv", samples)
        write_json(output / "metrics.json", evaluate.summarize(samples, args.end_s))
        print(f"{variant}: {sum(row.scored for row in samples)} scored frames.")


def run_compare(args):
    paths = {"test": args.test, "baseline": args.baseline}
    weights = {"test": 1, "baseline": -1}
    arms = {name: evaluate.read_samples(path) for name, path in paths.items()}
    result = evaluate.paired_effects(arms, weights, args.seed, args.draws)
    write_json(args.output, result)


def run_factorial(args):
    arms = {name: evaluate.read_samples(getattr(args, name)) for name in ("fixed", "fixed_mr", "online_only", "online")}
    contrasts = {
        "adaptation_with_motion_range": {"online": 1, "fixed_mr": -1},
        "adaptation_without_motion_range": {"online_only": 1, "fixed": -1},
        "motion_range_with_adaptation": {"online": 1, "online_only": -1},
        "interaction": {"online": 1, "fixed_mr": -1, "online_only": -1, "fixed": 1},
    }
    result = {
        name: evaluate.paired_effects({key: arms[key] for key in weights}, weights, args.seed, args.draws)
        for name, weights in contrasts.items()
    }
    write_json(args.output, result)


def run_reversal(args):
    test = evaluate.read_samples(args.test)
    baseline = evaluate.read_samples(args.baseline)
    columns = {
        "test_nominal": (test, args.nominal), "baseline_nominal": (baseline, args.nominal),
        "test_perturbed": (test, args.perturbed), "baseline_perturbed": (baseline, args.perturbed),
    }
    arms = {
        name: [replace(row, condition="bias_interaction") for row in rows if row.condition == condition]
        for name, (rows, condition) in columns.items()
    }
    weights = {"test_nominal": -1, "baseline_nominal": 1, "test_perturbed": 1, "baseline_perturbed": -1}
    write_json(args.output, evaluate.paired_effects(arms, weights, args.seed, args.draws))


def scoring_options(parser, *, batch=False):
    choices = ["full", "overlap", "crossing"] + (["matched"] if batch else [])
    parser.add_argument("--window", choices=choices, default="full")
    parser.add_argument("--start-s", type=float, default=2.0)
    parser.add_argument("--end-s", type=float, default=4.5)
    parser.add_argument("--padding-s", type=float, default=0.25)


def filter_options(parser):
    parser.add_argument("--config", type=Path, default=SETTINGS)
    parser.add_argument("--return-model", choices=RETURN_MODELS, default="bounded")
    parser.add_argument("--update-time", choices=("sample", "arrival"), default="sample")
    parser.add_argument("--calibration-terms", choices=("both", "spatial", "temporal"), default="both")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m altimetry", description="Vision-aided laser altimetry.")
    commands = parser.add_subparsers(dest="command", required=True)

    single = commands.add_parser("replay", help="Estimate the common-datum height of one trajectory.")
    filter_options(single)
    single.add_argument("--record", type=Path, required=True)
    single.add_argument("--output", type=Path, required=True)
    single.add_argument("--step-height-m", type=float, required=True)
    single.add_argument("--initial-height-m", type=float, required=True)
    single.add_argument("--initial-mode-prior", type=float, nargs=3, metavar=("G", "P", "U"))
    single.add_argument("--variant", choices=VARIANTS, default="online")
    single.add_argument("--calibration", type=Path)
    single.add_argument("--edge-offset-m", type=float, default=0)
    single.add_argument("--clock-offset-s", type=float, default=0)
    single.add_argument("--range-bias-m", type=float, default=0)
    single.set_defaults(handler=run_record)

    cal = commands.add_parser("calibrate", help="Fit spatial and clock offsets from edge passes.")
    cal.add_argument("--config", type=Path, default=SETTINGS)
    cal.add_argument("--input", type=Path, required=True)
    cal.add_argument("--output", type=Path, required=True)
    cal.add_argument("--mode", choices=("joint", "spatial", "temporal"), default="joint")
    cal.add_argument("--return-model", choices=RETURN_MODELS, default="bounded")
    cal.set_defaults(handler=run_calibration)

    edges = commands.add_parser("edges", help="Project image contours and compute signed metric edge distances.")
    edges.add_argument("--manifest", type=Path, required=True)
    edges.add_argument("--output", type=Path, required=True)
    edges.set_defaults(handler=lambda args: extract_edges(args.manifest, args.output))

    score = commands.add_parser("evaluate", help="Score a trajectory against timestamped reference data.")
    scoring_options(score)
    score.add_argument("--estimates", type=Path, required=True)
    score.add_argument("--truth", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--trajectory", default="trajectory")
    score.add_argument("--condition", default="default")
    score.add_argument("--role", choices=("crossing", "descent", "other"), default="crossing")
    score.set_defaults(handler=run_evaluation)

    batch = commands.add_parser("batch", help="Replay and score recorded trajectories on common windows.")
    filter_options(batch)
    scoring_options(batch, batch=True)
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--variant", choices=VARIANTS, action="append")
    batch.add_argument("--seed", type=int, default=0)
    batch.set_defaults(handler=run_batch)

    compare = commands.add_parser("compare", help="Compute a paired trajectory-level RMSE contrast.")
    compare.add_argument("--test", type=Path, required=True)
    compare.add_argument("--baseline", type=Path, required=True)
    compare.set_defaults(handler=run_compare)

    factorial = commands.add_parser("factorial", help="Compute adaptation, motion–range, and interaction contrasts.")
    for name in ("fixed", "fixed-mr", "online-only", "online"):
        factorial.add_argument("--" + name, type=Path, required=True)
    factorial.set_defaults(handler=run_factorial)

    reversal = commands.add_parser("reversal", help="Compare the paired visual effect across two bias conditions.")
    reversal.add_argument("--test", type=Path, required=True)
    reversal.add_argument("--baseline", type=Path, required=True)
    reversal.add_argument("--nominal", required=True)
    reversal.add_argument("--perturbed", required=True)
    reversal.set_defaults(handler=run_reversal)

    for child in (compare, factorial, reversal):
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--draws", type=int, default=4000)
        child.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if hasattr(args, "window") and (args.start_s > args.end_s or args.padding_s < 0):
        parser.error("Scoring bounds must be ordered and padding must be nonnegative.")
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()

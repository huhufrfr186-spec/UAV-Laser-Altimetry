from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from altimetry import calibration
from altimetry.evaluate import Sample, paired_effects, summarize, switch_events
from altimetry.filter import Altimeter, Parameters, gaussian_edge_prior
from altimetry.geometry import Camera, signed_edge_distance, trace_footprint
from altimetry.replay import Motion, RangePacket, Vision, replay, write_csv


ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = Parameters.read(ROOT / "configs" / "altimetry.json")


class EstimatorTests(unittest.TestCase):
    def test_centered_beam_geometry(self):
        prior = gaussian_edge_prior(0, 0.10, 0.065)
        self.assertAlmostEqual(prior[2], 0.876, places=3)
        self.assertAlmostEqual(prior.sum(), 1)

    def test_uniform_mixed_mode_keeps_propagated_height(self):
        model = Altimeter(PARAMETERS, 0.27, "fixed", "uniform")
        before = model.propagate(model.initial_state(1.23), 0.02, 0.0009)
        after = model.update(before, 1.1, 0)
        self.assertAlmostEqual(after.heights[0, 2], 1.25)
        self.assertAlmostEqual(after.variances[0, 2], 0.05 ** 2 + 0.0009)

    def test_pure_update_matches_scalar_kalman(self):
        model = Altimeter(PARAMETERS, 0.27, "mr")
        prior = model.initial_state(1.0, [1, 0, 0])
        posterior = model.update(prior, 1.05, None)
        variance = PARAMETERS.initial_height_sd_m ** 2
        gain = variance / (variance + PARAMETERS.range_sd_m ** 2)
        self.assertAlmostEqual(posterior.heights[0, 0], 1 + gain * 0.05)
        self.assertAlmostEqual(posterior.variances[0, 0], (1 - gain) * variance)

    def test_bounded_likelihood_updates_mixed_height(self):
        model = Altimeter(PARAMETERS, 0.27, "fixed", "bounded")
        prior = model.initial_state(1.0)
        posterior = model.update(prior, 0.71, 0.0)
        self.assertLess(posterior.heights[0, 2], 0.995)
        self.assertAlmostEqual(model.estimate(posterior).motion_range_weight, 0)

    def test_motion_range_ignores_vision(self):
        model = Altimeter(PARAMETERS, 0.27, "mr")
        state = model.initial_state(1.0)
        a = model.estimate(model.update(state, 0.75, -0.20))
        b = model.estimate(model.update(state, 0.75, +0.20))
        self.assertEqual(a, b)
        self.assertAlmostEqual(a.motion_range_weight, 1)

    def test_online_update_normalizes_all_posteriors(self):
        model = Altimeter(PARAMETERS, 0.27)
        state = model.initial_state(1.0)
        initial = model.estimate(state)
        self.assertAlmostEqual(initial.motion_range_weight, 0.06)
        for distance in np.linspace(-0.40, 0.40, 35):
            reading = 1.0 if distance < 0.08 else 0.73
            state = model.update(model.propagate(state, 0, 0.012 ** 2), reading, float(distance))
            np.testing.assert_allclose(state.probabilities.sum(axis=1), 1.0)
            self.assertAlmostEqual(state.weights.sum(), 1.0)
            self.assertTrue(np.all(state.variances > 0))
        self.assertNotAlmostEqual(model.estimate(state).motion_range_weight, initial.motion_range_weight)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        times = np.arange(13) / 20
        self.motion = Motion(times, 0.10 * times, 0.001 * times, np.zeros_like(times))
        self.model = Altimeter(PARAMETERS, 0.27, "mr")

    def test_late_packets_replay_in_sample_order(self):
        first = RangePacket(0.05, 0.20, projected_range_m=1.04)
        second = RangePacket(0.10, 0.15, projected_range_m=1.02)
        late = replay(self.model, self.motion, [first, second], 1.0)
        ordered = replay(self.model, self.motion, [
            replace(first, arrival_time_s=0.05), replace(second, arrival_time_s=0.10),
        ], 1.0)
        self.assertAlmostEqual(late.estimates[2].height_m, 1.01)
        self.assertNotAlmostEqual(late.estimates[2].height_m, ordered.estimates[2].height_m)
        for a, b in zip(late.estimates[4:], ordered.estimates[4:]):
            self.assertAlmostEqual(a.height_m, b.height_m)
            self.assertAlmostEqual(a.height_sd_m, b.height_sd_m)
        self.assertEqual((late.processed_packets, late.expired_packets, late.pending_packets), (2, 0, 0))

    def test_expired_and_pending_packets(self):
        packets = [
            RangePacket(0.05, 0.55, projected_range_m=1.01),
            RangePacket(0.50, 0.70, projected_range_m=0.74),
        ]
        result = replay(self.model, self.motion, packets, 1.0)
        self.assertEqual((result.processed_packets, result.expired_packets, result.pending_packets), (0, 1, 1))
        self.assertAlmostEqual(result.estimates[-1].height_m, 1.06)

    def test_vision_does_not_interpolate_from_future_frame(self):
        vision = Vision(np.array([0.1, 0.3]), (-0.1, 0.1))
        self.assertIsNone(vision.at(0.2, 0.2))
        self.assertAlmostEqual(vision.at(0.2, 0.3), 0)

    def test_range_bias_and_sample_time_pitch(self):
        packet = RangePacket(0.15, 0.2, slant_range_m=1.2, tilt_rad=np.pi / 3)
        self.assertAlmostEqual(packet.projected(self.motion, 0.15, 0.2), 0.5)

    def test_motion_perturbation_preserves_initial_state_and_filter_noise(self):
        a = self.motion.with_increment_error(0.018, 0.005, np.random.default_rng(7))
        b = self.motion.with_increment_error(0.018, 0.005, np.random.default_rng(7))
        np.testing.assert_array_equal(a.cumulative_height, b.cumulative_height)
        np.testing.assert_array_equal(a.cumulative_variance, self.motion.cumulative_variance)
        self.assertEqual(a.cumulative_height[0], self.motion.cumulative_height[0])
        self.assertNotEqual(a.cumulative_height[-1], self.motion.cumulative_height[-1])


class CalibrationTests(unittest.TestCase):
    def test_signed_velocity_information_rank(self):
        constant = calibration.information_matrix(np.array([0.3, 0.3]), np.ones(2))
        reversing = calibration.information_matrix(np.array([-0.3, 0.3]), np.ones(2))
        self.assertAlmostEqual(np.linalg.det(constant), 0)
        self.assertGreater(np.linalg.det(reversing), 0)

    def test_bidirectional_sign_and_grid_fit(self):
        time = np.linspace(0, 3, 151)
        passes = []
        for speed in (-0.41, -0.27, 0.27, 0.41):
            true_edge = speed * (time - 1.5)
            observed_edge = true_edge + 0.11 + speed * 0.15
            height = np.full_like(time, 1.03)
            step = np.full_like(time, 0.27)
            fraction = np.clip((true_edge + 0.07) / 0.14, 0, 1)
            ranges = height - fraction * step
            passes.append(calibration.CalibrationPass(time, observed_edge, ranges, height, step, np.full_like(time, speed)))
        result = calibration.fit(PARAMETERS, passes)
        self.assertAlmostEqual(result.edge_offset_m, 0.11)
        self.assertAlmostEqual(result.clock_offset_s, 0.15)


class GeometryTests(unittest.TestCase):
    def test_metric_edge_sign(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[20:80, 40:80] = (0, 255, 0)
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[2, 3] = 1.2
        camera = Camera.from_pose([[100, 0, 50], [0, 100, 50], [0, 0, 1]], [], pose)
        bands = [[[50, 100, 100], [70, 255, 255]]]
        for x, expected in [(0.0, 0.1), (-0.2, -0.1)]:
            value = signed_edge_distance(
                image, camera, np.array([x, 0.0, 1.2]), [0, 0, -1], 0.2, bands, 100, 1,
            )
            self.assertAlmostEqual(value, expected)

    def test_footprint_across_platform_edge(self):
        polygon = np.array([[0, -2], [2, -2], [2, 2], [0, 2]])
        footprint = trace_footprint(np.array([0, 0, 1]), [0, 0, -1], 0.1, 0.27, polygon, 0.2)
        self.assertTrue(footprint.overlap)
        self.assertEqual(footprint.return_label, "G")
        self.assertGreater(footprint.slant_range_m, 0.99)


class EvaluationTests(unittest.TestCase):
    def test_switch_confirms_on_third_label(self):
        time = np.arange(11) / 20
        events = switch_events(time, ["G", "G", "G", "P", "P", "U", "P", "P", "P", "P", "P"])
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0].onset_s, 0.30)
        self.assertAlmostEqual(events[0].confirmation_s, 0.40)

    def test_actual_false_alarm_and_selective_labeling(self):
        rows = [
            Sample("d", "bias", "descent", i / 20, 1.0, 1.02, "G", "P", False, True)
            for i in range(5)
        ]
        scores = summarize(rows)["bias"]
        self.assertEqual(scores["descent_false_alarms"], 1)
        self.assertEqual(scores["all_scored"]["pure_truth_wrong_labels"], 5)
        self.assertAlmostEqual(scores["all_scored"]["rmse_cm"], 2)

    def test_paired_and_pooled_statistics_weight_trajectories_differently(self):
        baseline = [
            Sample(trajectory, "bias", "crossing", i / 20, 0.0, 0.01, "G", "G", False, True)
            for trajectory, length in (("one", 1), ("three", 3))
            for i in range(length)
        ]
        test = [replace(row, height_m=0.0 if row.trajectory == "one" else 0.03) for row in baseline]
        report = paired_effects({"test": test, "baseline": baseline}, {"test": 1, "baseline": -1}, 11, 100)
        result = report["bias"]["crossing"]
        self.assertAlmostEqual(result["paired_mean_cm"], 0.5)
        self.assertAlmostEqual(result["pooled_rmse_by_arm_cm"]["test"], np.sqrt(27 / 4))


class CommandLineTests(unittest.TestCase):
    def test_replay_matched_batch_comparison_and_factorial(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("ALTIMETRY_TEST_SCRATCH")) as folder:
            root = Path(folder)
            records = []
            for role in ("crossing", "descent"):
                directory = root / role
                t = np.round(np.arange(15) * 0.05, 2)
                truth = [{"time_s": value, "height_m": 1.0, "return_label": "G", "footprint_overlap": 0} for value in t]
                ranges = []
                for index, value in enumerate(t):
                    after = index >= 7
                    truth[index]["height_m"] -= 0.27 if after and role == "descent" else 0
                    truth[index]["return_label"] = "P" if after and role == "crossing" else "G"
                    truth[index]["footprint_overlap"] = int(role == "crossing" and 6 <= index <= 8)
                    ranges.append({"sample_time_s": value, "projected_range_m": 0.73 if after else 1.0})
                motion = [{
                    "time_s": value, "delta_z_m": -0.27 if role == "descent" and i == 7 else 0,
                } for i, value in enumerate(t)]
                vision = [{"time_s": value, "edge_distance_m": value - 0.34 if role == "crossing" else -0.4} for value in t]
                for name, rows in (("truth", truth), ("range", ranges), ("motion", motion), ("vision", vision)):
                    write_csv(directory / f"{name}.csv", rows, rows[0].keys())
                records.append({
                    "id": role, "role": role, "path": role, "pair_id": "pair1",
                    "initial_height_m": 1.0, "step_height_m": 0.27,
                })
            manifest = root / "manifest.json"
            biased = [dict(record, condition="bias22_high", vision_bias_m=0.22) for record in records]
            manifest.write_text(json.dumps({"records": records + biased}), encoding="utf-8")

            def run(*args):
                subprocess.run([sys.executable, "-m", "altimetry", *map(str, args)], cwd=ROOT, check=True, capture_output=True, text=True)

            estimates = root / "estimates.csv"
            run("replay", "--record", root / "crossing", "--step-height-m", ".27", "--initial-height-m", "1", "--output", estimates)
            self.assertEqual(len(estimates.read_text().splitlines()), 16)
            run("evaluate", "--estimates", estimates, "--truth", root / "crossing/truth.csv",
                "--output", root / "single_score", "--window", "overlap", "--start-s", "0", "--end-s", ".7")
            metrics = json.loads((root / "single_score/metrics.json").read_text())
            self.assertEqual(metrics["default"]["all_scored"]["frames"], 3)
            run("batch", "--manifest", manifest, "--output", root / "results", "--window", "matched",
                "--start-s", "0", "--end-s", ".7", "--variant", "fixed", "--variant", "fixed-mr",
                "--variant", "online-only", "--variant", "online", "--variant", "mr")
            online = root / "results/online/samples.csv"
            mr = root / "results/mr/samples.csv"
            run("compare", "--test", online, "--baseline", mr, "--output", root / "paired.json")
            comparison = json.loads((root / "paired.json").read_text())
            self.assertEqual(comparison["default"]["crossing"]["trajectories"], 1)
            run("factorial", "--fixed", root / "results/fixed/samples.csv", "--fixed-mr", root / "results/fixed-mr/samples.csv",
                "--online-only", root / "results/online-only/samples.csv", "--online", online, "--output", root / "factorial.json")
            factorial = json.loads((root / "factorial.json").read_text())
            a = factorial["adaptation_with_motion_range"]["default"]["crossing"]["paired_mean_cm"]
            b = factorial["adaptation_without_motion_range"]["default"]["crossing"]["paired_mean_cm"]
            c = factorial["interaction"]["default"]["crossing"]["paired_mean_cm"]
            self.assertAlmostEqual(a - b, c)
            run("reversal", "--test", online, "--baseline", mr, "--nominal", "default",
                "--perturbed", "bias22_high", "--output", root / "reversal.json")
            reversal = json.loads((root / "reversal.json").read_text())
            delta = reversal["bias_interaction"]["crossing"]["paired_mean_cm"]
            self.assertAlmostEqual(delta, (
                comparison["bias22_high"]["crossing"]["paired_mean_cm"]
                - comparison["default"]["crossing"]["paired_mean_cm"]
            ))


if __name__ == "__main__":
    unittest.main()

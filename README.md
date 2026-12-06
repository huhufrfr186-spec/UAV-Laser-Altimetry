# Vision-Aided Laser Altimetry with Reference-Surface Switching

## Environment

Python 3.11.7, NumPy 1.26.4, OpenCV 4.10.0.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

## Trajectory files

All timestamps are seconds on a common time base. The world vertical axis points upward. Ground elevation is zero. Heights and distances are in meters.

| File | Required columns | Optional columns |
| --- | --- | --- |
| motion.csv | time_s, delta_z_m | variance_m2, tilt_rad |
| range.csv | sample_time_s, projected_range_m or slant_range_m | arrival_time_s, tilt_rad |
| vision.csv | time_s, edge_distance_m | |
| outputs.csv | time_s | |
| truth.csv | time_s, height_m | return_label, footprint_overlap |

Motion increments span successive timestamps. The first row has zero increment and variance. Omitting a later variance uses the nominal motion variance. Output timestamps coincide with motion knots. Omitting outputs.csv uses all motion knots. A blank edge distance marks a missing contour. Positive distance places the beam intersection inside the platform. Range arrival defaults to sample time. A slant range uses the packet tilt or the motion tilt interpolated at sample time. Return labels are G (ground), P (platform), U (mixed), and S (side). Footprint overlap is 0 or 1.

## Image edges

~~~powershell
python -m altimetry edges --manifest data/crossing_001/images.json --output data/crossing_001/vision.csv
~~~

The image manifest contains intrinsics (3 × 3), distortion (OpenCV coefficients), platform_height_m, hsv_bands (pairs of lower and upper HSV bounds), and frames. Each frame contains time_s, image, world_from_camera (4 × 4), beam_origin_m (3), and beam_direction_world (3). Image paths are relative to the manifest. The camera uses the OpenCV optical axis. Optional manifest fields are min_contour_area_px and border_px.

## Spatial and clock calibration

~~~powershell
python -m altimetry calibrate --input data/calibration.csv --mode joint --output results/calibration.json
~~~

The calibration CSV contains pass_id, time_s, edge_distance_m, projected_range_m, known_height_m, and step_height_m. An optional edge_velocity_mps column supplies signed edge-normal velocity. Positive clock offset shifts the sample earlier. The JSON records the selected spatial and clock offsets and the profiled loss on the clock grid.

## Height replay

~~~powershell
python -m altimetry replay --record data/crossing_001 --step-height-m 0.27 --initial-height-m 1.20 --calibration results/calibration.json --output results/crossing_001.csv
~~~

Filter options are online, online-only, fixed-mr, fixed, weak, reject, and mr. Return options are bounded and uniform. Update times are sample and arrival. Calibration terms are both, spatial, and temporal. Filter and calibration parameters are in configs/altimetry.json.

## Matched-range evaluation

A batch manifest has a records array. Each record identifies a trajectory directory relative to the manifest. Record IDs are unique within a condition. Use the same IDs for corresponding trajectories across bias conditions.

~~~json
{
  "records": [
    {
      "id": "crossing_001",
      "path": "crossing_001",
      "pair_id": "pair_001",
      "role": "crossing",
      "condition": "zero_high",
      "step_height_m": 0.27,
      "initial_height_m": 1.20,
      "motion_error": "high"
    },
    {
      "id": "descent_001",
      "path": "descent_001",
      "pair_id": "pair_001",
      "role": "descent",
      "condition": "zero_high",
      "step_height_m": 0.27,
      "initial_height_m": 1.20,
      "motion_error": "high"
    }
  ]
}
~~~

Optional per-record fields are calibration, initial_mode_prior, range_bias_m, edge_offset_m, clock_offset_s, motion_error, vision_bias_m, reference_edge_offset_m, and additional_packet_delay_s. Calibration is a JSON path relative to the batch manifest. Motion error accepts low and high. A positive vision bias adds to the input edge distance. The reference edge offset is the total signed bias before calibration and defaults to vision_bias_m when supplied. Packet delay shifts the arrival time. A matched pair shares the crossing trajectory’s overlap window, padded by 0.25 s and clipped to 2.00–4.50 s by default.

For the reversal contrast, add a bias22_high condition using the same trajectory IDs, with vision_bias_m set to the signed bias for each record.

~~~powershell
python -m altimetry batch --manifest data/matched.json --window matched --variant fixed --variant fixed-mr --variant online-only --variant online --variant mr --output results/matched
python -m altimetry compare --test results/matched/online/samples.csv --baseline results/matched/mr/samples.csv --output results/online_vs_mr.json
python -m altimetry factorial --fixed results/matched/fixed/samples.csv --fixed-mr results/matched/fixed-mr/samples.csv --online-only results/matched/online-only/samples.csv --online results/matched/online/samples.csv --output results/factorial.json
python -m altimetry reversal --test results/matched/online/samples.csv --baseline results/matched/mr/samples.csv --nominal zero_high --perturbed bias22_high --output results/reversal.json
~~~

Height statistics use centimeters. Label rates are fractions. Bootstrap intervals resample complete trajectories within each condition and maneuver.

## Tests

~~~powershell
python -m unittest discover -s tests -v
~~~

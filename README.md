# birdsEye

> **Version note** — `main` is v2 (3-D ray casting, SE(3) poses, one documented frame convention), under active development. The v1 SQLite line used for the 2025 flights is tag [`v1.0.0`](https://github.com/harelab-ucsc/birdseye/tree/v1.0.0) / branch [`v1`](https://github.com/harelab-ucsc/birdseye/tree/v1). The held-out numbers of the article ([*Remote Sens.* **2026**, 18(24), 4243](https://doi.org/10.3390/rs18244243); R = 0.563, GMCF = 0.223) are reproduced exactly on `main`; see [Reproducing the article's held-out test](#reproducing-the-articles-held-out-test).

Review GUI for adjudicating detections: [birdseye-review](https://github.com/harelab-ucsc/birdseye-review).

Easy-up, Raspberry Pi4-based RTK basestation repository: [rtk-station](https://github.com/harelab-ucsc/rtk-station).

## Overview

birdsEye is a ROS 2 (`ament_python`) package for human-in-the-loop geospatial annotation of UAV camera-payload imagery. RTK-surveyed points ("clicks") are projected into every image of a flight to make training labels, and detections are projected back to the ground to score them.

Geometry and data:

- `birdseye/geometry/conventions.py` — the frame convention, in one place (numpy/scipy only): INS pose, camera pose, projection with optional plumb-bob distortion, radar ground plane, back-projection.
- `birdseye/flightdb.py` — reads and writes `flight_data.db` (convention 2): cameras, per-frame INS poses, clicks, metadata.
- `birdseye/labels.py` — label and detection files, labels from clicks by v1's rules, and the self-check that every label back-projects onto its click.
- `birdseye/evaluation/geospatial.py` — visibility (frame bounds, in-view tests) and the geospatial metrics: DBSCAN clustering of detections, recall, GMCF, AP. The ground model is the per-frame radar plane by default (v1, the published numbers), or any `GeometryBackend` such as a `MeshBackend` (clicks snapped onto it, occlusion), as in `annotator_node`.
- `birdseye/evaluation/projection_check.py` — projection residuals against AprilTags laid on surveyed points.
- `birdseye/geometry/legacy.py` — v1 geometry, used only to migrate v1 databases.
- `birdseye/geometry/se3.py` — `SE3` rigid-body pose type.

Nodes:

- `birdseye/flight_db_node.py` — records `birdseye_msgs/CaptureComplete` into `flight_data.db`.
- `birdseye/annotator_node.py` — projects clicks into each capture against a 3-D mesh (with occlusion) and writes labels.
- `birdseye/hloc_localizer.py` — hloc-based visual localization node.

Projection, CNN and planning:

- `birdseye/camera/` — `ProjectionEngine` over `FlatWorldBackend` / `MeshBackend` (`projection_models.py`), `PinholeCameraModel` and payload-calibration loading (`camera.py`), keyframe selection (`keyframes.py`), GeoJSON / point-cloud / GeoTIFF readers (`geo_datasets.py`).
- `birdseye/cnn/` — tile/frame loaders with explicit augmentation flags (`tile_loader.Augmentation`), the heatmap model (`generator.py`, EfficientNetV2-B3 + `heatmap_head_deep`, sigmoid or logit output; loads the published checkpoints), training, tiled inference, and flight-wide detection (`detect.py`).
- `birdseye/PathPlanner/` — flight-plan generation from surveyed clicks.

Scripts (`scripts/`):

- `migrate_v1_db.py` — converts v1 databases to convention 2 in place, with a byte-identical backup and acceptance checks.
- `labels_from_db.py` — writes `labels_<camera>.txt` for a flight, with the self-check and an optional AprilTag projection check.
- `detect_flight.py`, `score_detections.py` — run a checkpoint over a flight, score its detections against the clicks.
- Bag utilities (`images_from_bag.py`, `ffc_from_bag.py`, `altimetry_DEM.py`), `gen_leg_masks.py`, pose-uncertainty and design-bound analysis (`pose_uncertainty_prop.py`, `design_bound_lp.py`, `design_bound_ablation.py`; see `design_bound_lp.md`), `wilson_intervals.py`.

## Conventions

Notation: `T_a_b` maps coordinates in frame a to frame b (equivalently, the pose of a in b).

| Frame | Definition |
|---|---|
| world | UTM ENU of the flight's zone: easting, northing, WGS84 ellipsoidal height (m) |
| INS | body FRD; `T_ins_ned` from the INS position (N, E, −h) and its `qn2b` quaternion (x, y, z, w) |
| camera | OpenCV optical frame (x right, y down, z forward); `T_cam_world = T_NED_ENU · T_ins_ned · T_cam_ins` |
| ground | flat plane under the camera at camera height − radar range · cos(tilt) |

`flight_data.db` (convention 2) keeps the v1 table and column names:

- **Images:** one images table per camera (`<camera>_images_flight_data`). `x, y, z` = E, N, h of the INS, and `q, u, a, t` = `qn2b` (x, y, z, w).
- **Cameras:** `parameters_flight_data` holds K, the distortion `[k1, k2, p1, p2, k3]` and `T_cam_ins` per camera.
- **Metadata:** `meta_flight_data` records `convention = 2`, the UTM zone, the source, and which cameras' images are rectified.
- **Images on disk:** they live next to the database.

Label and detection files have one line per point:

```
<frame_idx> <image_path> <x>,<y>,<value>
```

`frame_idx` is the row in the camera's images table and `x, y` are pixels of the stored image. `value` is 1.0 for labels, the click tag in the annotator's labels, or the detector confidence for detections.

## Usage

Build in a ROS 2 workspace (needs `birdseye_msgs`): `colcon build --packages-select birdseye`, then `source install/setup.bash`.

During a flight, record captures and label them:

```bash
ros2 run birdseye flight_db_node --ros-args \
  -p save_dir:=/path/to/flight \
  -p click_filepath:=/path/to/clicks.csv

ros2 run birdseye annotator_node --ros-args \
  -p yaml_filepath:=/path/to/payload_calibration.yaml \
  -p mesh_filepath:=/path/to/reconstruction_mesh \
  -p click_filepath:=/path/to/clicks.csv \
  -p save_dir:=/path/to/flight
```

`flight_db_node` parameters:

- `save_dir` — the directory `stream_processor` saves images to; `flight_data.db` is written there.
- `click_filepath` — the survey clicks.
- `cameras` — the cameras to record (default: all in the message).
- `rectified_cameras` — the cameras whose images `stream_processor` undistorts (default `rgb_1`–`rgb_4`).

The node can be restarted mid-flight and never deletes anything.

`annotator_node` parameters:

- `save_dir` — the same directory. Labels go to `labels_<camera>.txt` with frame indices looked up in `flight_data.db`. An index is −1 if the database row was not written yet; `labels.resolve_frames` fills it in.
- `debug:=true` — also writes `real.png` / `norm.png` for every capture.
- `rectified_cameras` — cameras whose images `stream_processor` saves undistorted (default `rgb_1`..`rgb_4`, as `flight_db_node`); the others are projected with their distortion.

After a flight:

```bash
# v1 databases (2025 flights) once: convert in place, keeping flight_data.v1.db
python3 scripts/migrate_v1_db.py --data-root $BIRDSEYE_DATA_ROOT [--dry-run] <flight dir> ...

# labels for every camera (flat ground at the radar plane, v1 rules; --mesh <world-frame mesh> for a 3-D ground)
python3 scripts/labels_from_db.py <flight dir> [--tags 1 2] [--apriltag-tag 8] [--mesh <mesh.ply>]

# detections and their scores
python3 scripts/detect_flight.py <flight dir> --camera rgb_1 --weights <checkpoint>.weights.h5 --thresh 0.08
python3 scripts/score_detections.py <flight dir> <flight dir>/detections_rgb_1.txt --camera rgb_1
```

`--help` on each script documents its options and checks.

## Reproducing the article's held-out test

The published detections were made by an earlier analysis script. `main` carries the same pipeline (`cnn/detect.py`; its docstrings cite the source).

On the migrated `2025_04_16/pieranch_rect` with checkpoint 014:

```bash
python3 scripts/detect_flight.py <pieranch> --camera cam0 \
  --weights birdseye_224_224_014.weights.h5 --thresh 0.08 --bgr
python3 scripts/score_detections.py <pieranch> <pieranch>/detections_cam0.txt --camera cam0 \
  --rectified-pixels --bound detector --min-samples 2 --eps-predict 0.2
```

This gives R = 85/151 = 0.563 and GMCF = 69/309 = 0.223. On a GPU the detection file matches the published one up to cuDNN nondeterminism. On CPU the detections are byte-identical to the original script's.

Two details matter for exact reproduction:

- `--bgr`: the published detections were made with BGR input, while the models were trained on RGB. `detect_flight.py` uses RGB by default.
- `--rectified-pixels`: the detector remaps the 2025 images, which are stored unrectified.

## Tests

```bash
PYTHONPATH=$PWD python3 -m pytest test/ --ignore=test/test_copyright.py
```

`PYTHONPATH=$PWD` makes sure the checkout is tested rather than an installed copy. `test_copyright.py` needs ROS's `ament_copyright`. The AprilTag tests need `pupil_apriltags`; they are skipped without it.

## Branches and versions

| Ref | What | Status |
|---|---|---|
| `main` | v2 — 3-D ray casting, SE(3) poses, convention-2 flight databases, `flight_db_node`, `annotator_node` | active development |
| `v1` / tag `v1.0.0` | v1 — `sub_node` → SQLite, flat-world projection; the 2025 flights | frozen, bug fixes only |
| `pose-bound` | v1 snapshot linked by the current manuscript draft | frozen; removed after the revised manuscript cites `v1.0.0` |
| tags `archive/*` | retired experiment branches (YOLO/CNN training, ceres pose optimizer, early KML/CSV path planners, ortho mosaicking prototypes) | read-only history |

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff) (GitHub: "Cite this repository"). Please cite the article:

```bibtex
@article{masters2026birdseye,
  title   = {Human-in-the-Loop Geospatial Annotation for Rapid Dataset Construction in Field-Deployed {UAV} Systems},
  author  = {Masters, Morgan and Korycki, Adam and Bender, Nikolaas and Altaffer, T. Luca and Kuipers, Nick and Josephson, Colleen and McGuire, Steve},
  journal = {Remote Sensing},
  volume  = {18},
  number  = {24},
  pages   = {4243},
  year    = {2026},
  doi     = {10.3390/rs18244243},
  url     = {https://www.mdpi.com/2072-4292/18/24/4243}
}
```

## License

MIT — see [`LICENSE`](LICENSE).

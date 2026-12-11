#!/usr/bin/env python3
"""Write labels_<camera>.txt for a convention-2 flight, by v1's rules.

For every frame with RTK fix and tilt-corrected radar altitude above
--min-altitude, the clicks are placed on the frame's radar ground plane,
projected, and the ones inside the image shrunk by --buffer-px become labels
(value 1.0). With --mesh, the clicks are instead moved vertically onto the mesh
(within 20 m) and clicks hidden behind it are dropped, as annotator_node does.
Afterwards each label is back-projected onto its click (labels.check_labels);
the script fails if any is off by more than 1e-6 m (1e-3 m with --mesh: Open3D
raycasts in float32).

Pixels are in the stored images' frame. --rectified-pixels writes them in
v1's rectified frame instead (v1 labelled remapped copies of the raw 2025
images); use it only to compare with v1 label files.

With --apriltag-tag N, clicks with tag N are AprilTag centers: the detected
tag centers are compared with their projections, and the residuals go to
projection_check.json (see birdseye.evaluation.projection_check).

    python3 scripts/labels_from_db.py <flight dir> [--camera rgb_1 ...] [--tags 1 2]
"""

import argparse
import json
import sys
from pathlib import Path

from birdseye import flightdb, labels
from birdseye.evaluation import geospatial, projection_check

SELF_CHECK_M = 1e-6
MESH_SELF_CHECK_M = 1e-3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flight", type=Path, help="flight directory (or its flight_data.db)")
    p.add_argument("--camera", nargs="+", help="cameras to label (default: all)")
    p.add_argument("--tags", nargs="+", type=int, help="click tags to label (default: all clicks)")
    p.add_argument("--buffer-px", type=float, default=geospatial.V1_BUFFER_PX,
                   help="inner-bound buffer in pixels (default: v1's %(default)s)")
    p.add_argument("--min-altitude", type=float, default=labels.V1_MIN_ALTITUDE,
                   help="minimum tilt-corrected radar altitude in m (default: %(default)s)")
    p.add_argument("--any-rtk", action="store_true", help="also label frames without RTK fix")
    p.add_argument("--rectified-pixels", action="store_true", help="write pixels in v1's rectified frame")
    p.add_argument("--apriltag-tag", type=int, help="click tag of AprilTag centers; writes projection_check.json")
    p.add_argument("--mesh", type=Path, help="ground mesh in world coordinates (default: radar ground plane)")
    p.add_argument("--out-dir", type=Path, help="output directory (default: the flight directory)")
    args = p.parse_args(argv)

    flight = flightdb.load_flight(args.flight)
    if args.rectified_pixels:
        flight = flight.with_rectified_pixels()
    ground = None
    if args.mesh:
        from birdseye.camera.projection_models import MeshBackend  # Open3D: only with --mesh

        ground = MeshBackend.from_file(args.mesh)
    tolerance = SELF_CHECK_M if ground is None else MESH_SELF_CHECK_M
    out_dir = args.out_dir or flight.path
    out_dir.mkdir(parents=True, exist_ok=True)
    click_idx = labels.target_clicks(flight, args.tags)
    check = {}
    failed = []

    for camera in args.camera or sorted(flight.cameras):
        frames = labels.labelled_frames(flight, camera, args.min_altitude, not args.any_rtk)
        result = labels.labels_from_flight(flight, camera, frames, click_idx, args.buffer_px, ground)
        labels.write_labels(out_dir / f"labels_{camera}.txt", result)
        error = labels.check_labels(flight, camera, result, ground)
        if not error <= tolerance:  # NaN (a ray missed the ground) fails too
            failed.append(camera)
        print(f"{camera}: {len(result)} labels in {len(set(result.frame_idx.tolist()))} of "
              f"{len(frames)} labelled frames ({len(flight.frames[camera])} total); "
              f"self-check max {error:.3g} m")
        if args.apriltag_tag is not None:
            matches = projection_check.apriltag_residuals(
                flight, camera, frames, args.apriltag_tag, args.buffer_px, projection_check.v1_detector(),
                ground=ground,
            )
            summary = projection_check.summarize(matches)
            check[camera] = {**summary, "detections": matches}
            print(f"{camera}: AprilTag check {summary}")

    if args.apriltag_tag is not None:
        report = {
            "flight": str(flight.path),
            "apriltag_tag": args.apriltag_tag,
            "apriltag_clicks": int((flight.click_tags == args.apriltag_tag).sum()),
            "buffer_px": args.buffer_px,
            "rectified_pixels": args.rectified_pixels,
            "mesh": str(args.mesh) if args.mesh else None,
            "cameras": check,
        }
        (out_dir / "projection_check.json").write_text(json.dumps(report, indent=1))

    if failed:
        print(f"self-check FAILED for {failed}: labels do not back-project onto their clicks", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Score a detection file against a convention-2 flight's clicks.

1. Frames: tilt-corrected radar altitude above --min-altitude (3.0 m);
   --rtk-fix-only also requires RTK fix.
2. Recall denominator: the clicks (--tags, default all) placed on each frame's
   radar ground plane and in view, with --bound and --buffer-px, in at least
   one frame (geospatial.clicks_in_view).
3. Detections of those frames are back-projected onto their frame's radar
   ground plane (labels.to_ground).
   With --mesh, both use the mesh instead: clicks are moved vertically onto it
   and must be in line of sight, and detections back-project onto it.
4. geospatial.s2d (DBSCAN --eps / --min-samples, clicks join a cluster within
   --eps-predict): recall over the in-view clicks and GMCF; plus
   geospatial.geospatial_ap against the in-view clicks (--match-radius).

Defaults are v1's (diff: eps 0.2, min_samples 10, eps_predict 0.35; v1
bound). The published held-out test (pieranch, R = 0.563, GMCF = 0.223) used:
    python3 scripts/score_detections.py <pieranch> val_014.txt --camera cam0 \\
        --rectified-pixels --bound detector --min-samples 2 --eps-predict 0.2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from birdseye import flightdb, labels
from birdseye.evaluation import geospatial


def score(flight, camera, detections, frames, click_idx, buffer_px, bound, eps, min_samples, eps_predict,
          match_radius, ground=None):
    """The scoring steps 2-4 above; returns a JSON-ready dict."""
    in_view = geospatial.clicks_in_view(flight, camera, frames, click_idx, buffer_px, bound, ground)
    clicks = flight.clicks[click_idx[in_view]]
    world = labels.to_ground(flight, camera, detections, frames, ground)
    kept = ~np.isnan(world[:, 0])
    result = geospatial.s2d(clicks, world[kept], eps, eps_predict, min_samples)
    ap = geospatial.geospatial_ap(world[kept], detections.value[kept], clicks, match_radius)
    return {
        "recall": result["recall"],
        "gmcf": result["gmcf"],
        "hits": result["hits"],
        "clicks_in_view": result["n_clicks"],
        "clicks": int(len(click_idx)),
        "clusters": result["n_clusters"],
        "matched_clusters": result["matched_clusters"],
        "detections": int(len(detections)),
        "detections_scored": int(kept.sum()),
        "frames": len(frames),
        "ap_v1": ap["ap_v1"],
        "ap101": ap["ap101"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flight", type=Path, help="flight directory (or its flight_data.db)")
    p.add_argument("detections", type=Path, help="detection file (fi img x,y,conf)")
    p.add_argument("--camera", required=True)
    p.add_argument("--rectified-pixels", action="store_true",
                   help="detections are in rectified pixels (detect_flight.py on unrectified images)")
    p.add_argument("--tags", nargs="+", type=int, help="click tags to score against (default: all)")
    p.add_argument("--bound", choices=["v1", "detector"], default="v1")
    p.add_argument("--buffer-px", type=float, default=geospatial.V1_BUFFER_PX)
    p.add_argument("--min-altitude", type=float, default=labels.V1_MIN_ALTITUDE)
    p.add_argument("--rtk-fix-only", action="store_true")
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--min-samples", type=int, default=10)
    p.add_argument("--eps-predict", type=float, default=0.35)
    p.add_argument("--match-radius", type=float, default=0.35, help="AP matching radius in m")
    p.add_argument("--mesh", type=Path, help="ground mesh in world coordinates (default: radar ground plane)")
    p.add_argument("--json", type=Path, help="also write the result here")
    args = p.parse_args(argv)

    flight = flightdb.load_flight(args.flight)
    if args.rectified_pixels:
        flight = flight.with_rectified_pixels()
    ground = None
    if args.mesh:
        from birdseye.camera.projection_models import MeshBackend  # Open3D: only with --mesh

        ground = MeshBackend.from_file(args.mesh)
    frames = labels.labelled_frames(flight, args.camera, args.min_altitude, args.rtk_fix_only)
    result = score(
        flight, args.camera, labels.read_labels(args.detections), frames,
        labels.target_clicks(flight, args.tags), args.buffer_px, args.bound,
        args.eps, args.min_samples, args.eps_predict, args.match_radius, ground,
    )
    result["settings"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    print(json.dumps({k: v for k, v in result.items() if k != "settings"}, indent=1))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

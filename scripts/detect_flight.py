#!/usr/bin/env python3
"""Run the heatmap CNN over a convention-2 flight and write detections.

Frames: those whose raw radar slant range exceeds --min-range (3.0 m, as the
published detector). Each stored image is remapped to the rectified frame
unless it already is (see birdseye.cnn.detect), so for a camera with
unrectified images the detections are in rectified pixels and must be scored
with score_detections.py --rectified-pixels.

Output: <out> in the published format ``fi img x,y,conf``.

To reproduce the published held-out detections (val_014.txt, pieranch):
    python3 scripts/detect_flight.py <pieranch> --camera cam0 \\
        --weights birdseye_224_224_014.weights.h5 --thresh 0.08 --bgr
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from birdseye import flightdb, labels
from birdseye.cnn import detect
from birdseye.evaluation import geospatial


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flight", type=Path, help="flight directory (or its flight_data.db)")
    p.add_argument("--camera", required=True)
    p.add_argument("--weights", type=Path, required=True, help="heatmap checkpoint (.weights.h5)")
    p.add_argument("--thresh", type=float, required=True, help="heatmap threshold (v1 0.03, published 0.08)")
    p.add_argument("--buffer-px", type=float, default=geospatial.V1_BUFFER_PX)
    p.add_argument("--min-range", type=float, default=3.0, help="minimum raw radar slant range in m")
    p.add_argument("--bgr", action="store_true",
                   help="feed BGR images to the model, as v1 and the published detector did "
                        "(the models were trained on RGB)")
    p.add_argument("--out", type=Path, help="output file (default: <flight>/detections_<camera>.txt)")
    args = p.parse_args(argv)

    flight = flightdb.load_flight(args.flight)
    radalt = flight.frames[args.camera].radalt
    frames = np.flatnonzero(np.abs(radalt) > args.min_range).tolist()
    model = detect.load_heatmap_model(args.weights)
    t0 = time.time()

    def progress(n, total):
        if n % 25 == 0 or n == total:
            print(f"  {n}/{total} frames, {(time.time() - t0) / 60:.1f} min", flush=True)

    result = detect.detect_flight(flight, args.camera, model, frames, args.thresh, args.buffer_px, args.bgr, progress)
    out = args.out or flight.path / f"detections_{args.camera}.txt"
    labels.write_detections(out, result)
    print(f"{len(result)} detections in {len(frames)} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

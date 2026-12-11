"""Projection check against AprilTags laid on surveyed points.

The labels are only as good as the projection chain (INS pose, T_cam_ins,
intrinsics, ground model). Where an AprilTag lies on a surveyed point,
the tag's detected center in the image measures that chain directly: the
surveyed point is projected exactly as the labels are (onto the frame's radar
ground plane or a ``ground`` backend, ``geospatial.clicks_on_ground``), and the
residual is detected minus projected. The detected center is also
back-projected onto the same ground to give the horizontal error in meters.
Which click tag marks AprilTag centers is up to the campaign.

Detector settings are v1's (v1.0.0:birdseye/birdseye.py:249-257).
"""

import cv2
import numpy as np

from birdseye.evaluation.geospatial import clicks_on_ground, in_view


def v1_detector():
    """The v1 ``pupil_apriltags`` detector, as a function gray image -> (N,2) centers."""
    from pupil_apriltags import Detector

    detector = Detector(
        families="tag36h11",
        nthreads=2,
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0,
    )
    return lambda gray: np.array([r.center for r in detector.detect(gray)]).reshape(-1, 2)


def apriltag_residuals(flight, camera, frames, tag, buffer_px, detect, match_px=50.0, ground=None):
    """Match AprilTag detections to projected AprilTag clicks (click tag ``tag``).

    For each frame of ``frames`` with an AprilTag click in view (same
    visibility as the labels), ``detect`` runs on the stored image and each
    detected center is matched to the nearest in-view AprilTag click within
    ``match_px``. Returns one dict per match: frame, click index, detected and
    projected pixels, residual (px) and horizontal ground error (m).
    """
    tag_idx = np.flatnonzero(flight.click_tags == tag)
    matches = []
    if len(tag_idx) == 0:
        return matches
    for i in frames:
        ground_pts = clicks_on_ground(flight, camera, i, tag_idx, ground)
        projected, visible = in_view(flight, camera, i, ground_pts, buffer_px, ground=ground)
        if not visible.any():
            continue
        gray = cv2.imread(flight.frames[camera].image_path[i], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(flight.frames[camera].image_path[i])
        detected = detect(gray)
        if len(detected) == 0:
            continue
        candidates = np.flatnonzero(visible)
        world = flight.backproject(camera, i, detected, ground)
        for d, center in enumerate(detected):
            dist = np.linalg.norm(projected[candidates] - center, axis=1)
            k = candidates[np.argmin(dist)]
            if dist.min() > match_px:
                continue
            matches.append(
                {
                    "frame": int(i),
                    "click": int(tag_idx[k]),
                    "detected_px": [float(v) for v in center],
                    "projected_px": [float(v) for v in projected[k]],
                    "residual_px": [float(v) for v in center - projected[k]],
                    "ground_error_m": float(np.linalg.norm(world[d, :2] - ground_pts[k, :2])),
                }
            )
    return matches


def summarize(matches):
    """Counts and median / 95th percentile / max of the pixel residual norm
    and the ground error."""
    if not matches:
        return {"matches": 0}
    px = np.linalg.norm([m["residual_px"] for m in matches], axis=1)
    m = np.array([m["ground_error_m"] for m in matches])
    stats = lambda a: {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}  # noqa: E731
    return {
        "matches": len(matches),
        "frames": len({mm["frame"] for mm in matches}),
        "residual_px": stats(px),
        "ground_error_m": stats(m),
    }

"""Geospatial evaluation, ported from v1 ``birdseye.py`` and, where noted,
from the birdseye_CNN_data scripts that produced the published held-out
numbers (LLM-written; ported on the author's request, for review).

Which points count as *in view* of a frame:

- ``bound``: the image rectangle shrunk by a buffer, as v1's
  ``_2DFrameVertices`` / ``_2DInnerBound`` / ``_2DOuterBound``
  (v1.0.0:birdseye/birdseye.py:225-238).
- ``camera_bound``: the same rectangle in the pixel coordinates of a camera's
  stored images; for rectified images its vertices are undistorted, as v1
  ``parseFlightDatabase`` did (:999-1004).
- ``detector_bound``: the slightly different rectangle of the published
  detections (run_detector.py).
- ``in_quad``: v1 ``inQuadrilateralCheck`` (:429-444), vectorized.
- ``in_view``, ``clicks_on_ground``, ``clicks_in_view``: the visibility tests
  used everywhere (labels, metrics). Their ``ground`` argument picks the
  ground model: None is each frame's radar flat-ground plane (v1, and the
  published numbers); a geometry backend (``MeshBackend``) places the clicks
  on it and drops points hidden behind it, as ``annotator_node`` does.

How detections on the ground score against the clicks (all horizontal, in m):

- ``dbscan_predict`` (:78) and ``s2d`` (``diff(..., 's2d')``, :102): cluster
  the detections with DBSCAN and assign each click to a cluster; recall is the
  fraction of clicks assigned, GMCF the fraction of clusters with a click.
- ``dbscan_filter`` (:530): the clusters themselves, noise removed.
- ``geospatial_ap`` (``compute_geospatial_mAP``, :555): greedy matching of
  confidence-ranked detections to clicks, v1's AP and a 101-point AP.
"""

from collections import Counter

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import auc, precision_recall_curve
from sklearn.neighbors import NearestNeighbors

from birdseye.geometry import conventions

# v1 self.scale * self.noise: the 2025 camera's projection sigma, in pixels.
V1_BUFFER_PX = 81.5

# With a ground backend: clicks move vertically onto it within this distance
# (m), and points within this distance of the first hit count as seen
# (annotator_node.clicks_read; ProjectionEngine.visible_world_points).
SNAP_MAX_M = 20.0
OCCLUSION_EPS_M = 0.25


def bound(width, height, buffer_px):
    """Image rectangle shrunk by ``buffer_px`` on every side, as vertices (4,2).

    ``buffer_px`` = 0 gives the frame, > 0 an inner bound, < 0 an outer bound.
    The vertex order (top-left, top-right, bottom-right, bottom-left, in pixel
    coordinates with y down) is v1's; ``in_quad`` depends on it.
    """
    b = float(buffer_px)
    right = width - 1 - b
    bottom = height - 1 - b
    return np.array([[b, b], [right, b], [right, bottom], [b, bottom]])


def camera_bound(camera, buffer_px):
    """``bound`` in the pixel coordinates of ``camera``'s stored images.

    For rectified images the four vertices are undistorted (the edges stay
    straight lines between them, as in v1). For distorted images the bound is
    the plain rectangle.
    """
    quad = bound(camera.width, camera.height, buffer_px)
    if camera.rectified:
        quad = conventions.undistort_pixels(camera.K, camera.D, quad)
    return quad


def detector_bound(width, height, buffer_px):
    """The rectangle of the published detections and their in-view clicks:
    [b, w - b] x [b, h - b], with no -1 and never undistorted
    (birdseye_CNN_data/run_detector.py ``inner_bound``, sha256 ea2f4ea6...).
    Same vertex order as ``bound``."""
    b = float(buffer_px)
    return np.array([[b, b], [width - b, b], [width - b, height - b], [b, height - b]])


def in_quad(quad, points, truncate=True):
    """Mask (N,): points on the inner side of every edge of a convex polygon.

    For each edge k -> k+1 the cross product edge x (point - vertex k) must be
    >= 0. With ``truncate`` (v1), the cross product is truncated toward zero
    first (``int(det(...))``), so points less than 1/|edge| px outside an edge
    count as inside. Without it this is run_detector's ``inside`` test (a point
    on an edge is inside). NaN points are outside.
    """
    quad = np.asarray(quad, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    edges = np.roll(quad, -1, axis=0) - quad  # (n,2) vertex k -> k+1
    rel = points[:, None, :] - quad[None, :, :]  # (N,n,2) point - vertex k
    cross = edges[:, 0] * rel[..., 1] - edges[:, 1] * rel[..., 0]
    with np.errstate(invalid="ignore"):
        return np.all((np.trunc(cross) if truncate else cross) >= 0, axis=1)


def in_view(flight, camera, i, world_points, buffer_px, bound="v1", ground=None):
    """Project world points into frame ``i`` of ``camera``.

    Returns pixels (N,2) of the stored image and a mask (N,): in front of the
    camera and inside the image shrunk by ``buffer_px``. (v1 had no in-front
    test; for ground points under a down-looking camera it changes nothing, but
    it stops points behind the camera from projecting into view.) With a
    ``ground`` backend the points must also be in line of sight of the camera
    center (``OCCLUSION_EPS_M``).

    ``bound`` picks the rectangle: "v1" is ``camera_bound`` with v1's
    truncated test (labels); "detector" is ``detector_bound`` with an exact
    test (the published detections and their in-view clicks).
    """
    pixels, in_front = flight.project(camera, i, world_points)
    cam = flight.cameras[camera]
    if bound == "v1":
        inside = in_quad(camera_bound(cam, buffer_px), pixels)
    elif bound == "detector":
        inside = in_quad(detector_bound(cam.width, cam.height, buffer_px), pixels, truncate=False)
    else:
        raise ValueError(f"bound must be 'v1' or 'detector', not {bound!r}")
    visible = in_front & inside
    if ground is not None and visible.any():
        center = flight.cam_to_world(camera, i)[:3, 3]
        visible[visible] = ground.line_of_sight(center, np.asarray(world_points)[visible], OCCLUSION_EPS_M)
    return pixels, visible


def clicks_on_ground(flight, camera, i, click_idx, ground=None):
    """Clicks of ``click_idx`` placed on the ground of frame ``i``.

    ``ground`` None: (E, N) on frame ``i``'s radar ground plane, as v1
    ``frameProcessSetup`` did (:782); the surveyed heights are not used.
    Otherwise the surveyed points moved vertically onto the backend within
    ``SNAP_MAX_M`` (the same for every frame); NaN rows if there is no surface.
    """
    clicks = flight.clicks[click_idx]
    if ground is not None:
        return ground.snap_points_along_direction(clicks, direction=[0.0, 0.0, 1.0], max_distance=SNAP_MAX_M)
    clicks = clicks.copy()
    clicks[:, 2] = flight.ground_z(camera, i)
    return clicks


def clicks_in_view(flight, camera, frames, click_idx, buffer_px, bound="v1", ground=None):
    """Mask over ``click_idx``: clicks ``in_view`` (on the ``ground``, see
    ``clicks_on_ground``) in at least one frame of ``frames``. This is the
    recall denominator of the published held-out test ("in view under Eq. 1";
    birdseye_CNN_data geo_metrics.py ``geotags_in_view``, with
    ``bound="detector"`` and the radar plane)."""
    seen = np.zeros(len(click_idx), dtype=bool)
    for i in frames:
        clicks = clicks_on_ground(flight, camera, i, click_idx, ground)
        seen |= in_view(flight, camera, i, clicks, buffer_px, bound, ground)[1]
        if seen.all():
            break
    return seen


def _horizontal(points):
    """(N,2) or (N,3) points, a list or an array, possibly empty -> (N,2) E, N."""
    points = np.asarray(points, dtype=np.float64)
    return points.reshape(-1, points.shape[-1])[:, :2] if points.size else np.empty((0, 2))


def dbscan_predict(clustering, fit_data, new_data, eps):
    """Cluster label (or -1) for each point of ``new_data``, given a DBSCAN
    ``clustering`` fitted on ``fit_data``.

    A new point takes the most common label among the core samples within
    ``eps`` of it (ties: the label met first), or -1 if there are none. If
    the clustering has no core samples every point gets -1 (v1 raised there).
    """
    new_data = np.asarray(new_data, dtype=np.float64)
    core_points = fit_data[clustering.core_sample_indices_]
    core_labels = clustering.labels_[clustering.core_sample_indices_]
    if len(core_points) == 0:
        return np.full(len(new_data), -1)
    neighbors = NearestNeighbors(radius=eps).fit(core_points).radius_neighbors(new_data, return_distance=False)
    return np.array(
        [-1 if len(idx) == 0 else Counter(core_labels[idx]).most_common(1)[0][0] for idx in neighbors]
    )


def s2d(clicks, detections, eps=0.2, eps_predict=0.35, min_samples=10):
    """Score ground detections against clicks: v1 ``diff(clicks, dets, 's2d')``
    with the results returned instead of printed.

    The detections (E, N) are clustered with DBSCAN(eps, min_samples); each
    click joins the cluster of its core neighbors within ``eps_predict``.

    Returns a dict:
      recall            clicks in a cluster / clicks
      gmcf              clusters with a click / clusters (0 without clusters)
      hits, n_clicks, n_clusters, matched_clusters
      labels            (N_det,) DBSCAN label of each detection (-1 noise)
      click_labels      (N_click,) cluster of each click (-1 none)

    With no detections, recall and gmcf are 0 (v1 returned 0.0).
    """
    clicks = _horizontal(clicks)
    if len(clicks) == 0:
        raise ValueError("no clicks to score against")
    detections = _horizontal(detections)
    if len(detections) == 0:
        labels, click_labels = np.empty(0, dtype=int), np.full(len(clicks), -1)
    else:
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(detections)
        labels = clustering.labels_
        click_labels = dbscan_predict(clustering, detections, clicks, eps_predict)
    n_clusters = len(set(labels.tolist()) - {-1})
    matched = len(set(click_labels.tolist()) - {-1})
    hits = int(np.sum(click_labels != -1))
    return {
        "recall": hits / len(clicks),
        "gmcf": matched / n_clusters if n_clusters else 0.0,
        "hits": hits,
        "n_clicks": len(clicks),
        "n_clusters": n_clusters,
        "matched_clusters": matched,
        "labels": labels,
        "click_labels": click_labels,
    }


def dbscan_filter(points, eps=0.5, min_samples=3):
    """DBSCAN clusters of ``points`` (N,3) as a list of (k,3) arrays, noise
    removed, in label order."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return []
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit(points).labels_
    return [points[labels == label] for label in sorted(set(labels.tolist()) - {-1})]


def geospatial_ap(detections, confidences, clicks, match_radius=0.35):
    """Average precision of confidence-ranked ground detections.

    Detections are taken in descending confidence (v1's ``np.argsort``
    order). Each is a true positive if its nearest click (E, N) is within
    ``match_radius`` and not yet matched, otherwise a false positive; a
    detection whose nearest click is taken is not tried on the next one.

    Returns a dict:
      ap_v1      v1's value: ``auc`` of sklearn's precision-recall curve on
                 these TP/FP flags. Its recall is relative to the matched
                 clicks, not to all clicks, so missed clicks do not lower it.
                 NaN without true positives.
      ap101      101-point interpolated AP with recall over all clicks.
      precision, recall   (N_det,) after each ranked detection (recall over
                 all clicks)
      tp         (N_det,) bool, in ranked order
      order      (N_det,) ranked detection indices
    """
    detections = _horizontal(detections)
    confidences = np.asarray(confidences, dtype=np.float64)
    clicks = _horizontal(clicks)
    if len(clicks) == 0:
        raise ValueError("no clicks to score against")
    order = np.argsort(-confidences)
    matched = np.zeros(len(clicks), dtype=bool)
    tp = np.zeros(len(order), dtype=bool)
    for k, det in enumerate(detections[order]):
        dists = np.linalg.norm(clicks - det[:2], axis=1)
        nearest = np.argmin(dists)
        if dists[nearest] <= match_radius and not matched[nearest]:
            tp[k] = matched[nearest] = True

    cum_tp = np.cumsum(tp)
    precision = cum_tp / np.arange(1, len(tp) + 1)
    recall = cum_tp / len(clicks)
    levels = np.linspace(0.0, 1.0, 101)
    # Interpolated precision at recall r: the best precision at any recall >= r.
    best_after = np.maximum.accumulate(precision[::-1])[::-1] if len(tp) else precision
    first = np.searchsorted(recall, levels, side="left")
    ap101 = float(np.mean([best_after[i] if i < len(tp) else 0.0 for i in first]))

    if tp.any():
        p, r, _ = precision_recall_curve(tp.astype(int), confidences[order])
        ap_v1 = float(auc(r, p))
    else:
        ap_v1 = float("nan")
    return {"ap_v1": ap_v1, "ap101": ap101, "precision": precision, "recall": recall, "tp": tp, "order": order}

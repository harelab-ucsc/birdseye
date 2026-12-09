"""Geospatial evaluation, ported from v1 ``birdseye.py``.

This part defines which points count as *in view* of a frame:

- ``bound``: the image rectangle shrunk by a buffer, as v1's
  ``_2DFrameVertices`` / ``_2DInnerBound`` / ``_2DOuterBound``
  (v1.0.0:birdseye/birdseye.py:225-238).
- ``camera_bound``: the same rectangle in the pixel coordinates of a camera's
  stored images; for rectified images its vertices are undistorted, as v1
  ``parseFlightDatabase`` did (:999-1004).
- ``in_quad``: v1 ``inQuadrilateralCheck`` (:429-444), vectorized.
- ``in_view``: the one visibility test used everywhere (labels, metrics).

Clustering and the recall / GMCF / mAP metrics will follow in this module.
"""

import numpy as np

from birdseye.geometry import conventions

# v1 self.scale * self.noise: the 2025 camera's projection sigma, in pixels.
V1_BUFFER_PX = 81.5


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


def in_quad(quad, points):
    """Mask (N,): points on the inner side of every edge of a convex polygon.

    For each edge k -> k+1 the cross product edge x (point - vertex k) must be
    >= 0. As in v1, the cross product is truncated toward zero first
    (``int(det(...))``), so points less than 1/|edge| px outside an edge count
    as inside. NaN points are outside.
    """
    quad = np.asarray(quad, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    edges = np.roll(quad, -1, axis=0) - quad  # (n,2) vertex k -> k+1
    rel = points[:, None, :] - quad[None, :, :]  # (N,n,2) point - vertex k
    cross = edges[:, 0] * rel[..., 1] - edges[:, 1] * rel[..., 0]
    with np.errstate(invalid="ignore"):
        return np.all(np.trunc(cross) >= 0, axis=1)


def in_view(flight, camera, i, world_points, buffer_px):
    """Project world points into frame ``i`` of ``camera``.

    Returns pixels (N,2) of the stored image and a mask (N,): in front of the
    camera and inside ``camera_bound(camera, buffer_px)``. (v1 had no
    in-front test; for ground points under a down-looking camera it changes
    nothing, but it stops points behind the camera from projecting into view.)
    """
    pixels, in_front = flight.project(camera, i, world_points)
    quad = camera_bound(flight.cameras[camera], buffer_px)
    return pixels, in_front & in_quad(quad, pixels)

import cv2
import numpy as np

from birdseye.evaluation import geospatial as gs


def v1_inQuadrilateralCheck(frame, pts):
    """v1.0.0:birdseye/birdseye.py:429-444, verbatim (self and prints removed)."""
    n = len(frame)
    frame = np.array(frame)
    val = []
    ring = lambda y: [(x + 1) % y for x in range(y)]  # noqa: E731
    det = lambda x, y: x[0] * y[1] - x[1] * y[0]  # noqa: E731
    tmp1 = frame[ring(n)] - frame
    for v in pts:
        v = np.array(v)
        tmp2 = v - frame
        tmp = [int(det(tmp1[i], tmp2[i])) >= 0 for i in range(n)]
        val.append(sum(tmp))
    val = [True if i == 4.0 else False for i in val]
    return val


def v1_undistort_vertices(quad, K, D):
    """v1 parseFlightDatabase (:999-1004) vertex undistortion. OpenCV 5
    folded undistortPointsIter into undistortPoints."""
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 0.003)
    src = np.array(quad, dtype=np.float64)
    if hasattr(cv2, "undistortPointsIter"):
        out = cv2.undistortPointsIter(src, K, D, None, K, criteria)
    else:
        out = cv2.undistortPoints(src, K, D, R=None, P=K, criteria=criteria)
    return np.squeeze(out)


def test_bound_matches_v1_vertices():
    w, h, b = 1280, 800, 81.5
    v1_inner = ((b, b), (w - b - 1, b), (w - b - 1, h - b - 1), (b, h - b - 1))
    v1_outer = ((-b, -b), (w + b - 1, -b), (w + b - 1, h + b - 1), (-b, h + b - 1))
    v1_frame = ((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1))
    assert np.array_equal(gs.bound(w, h, b), v1_inner)
    assert np.array_equal(gs.bound(w, h, -b), v1_outer)
    assert np.array_equal(gs.bound(w, h, 0), v1_frame)


def test_in_quad_matches_v1_including_edge_truncation(down_flight):
    rng = np.random.default_rng(0)
    for quad in (gs.bound(1280, 800, 81.5), gs.camera_bound(down_flight.cameras["rgb_1"], 81.5)):
        pts = rng.uniform([-200, -200], [1480, 1000], size=(2000, 2))
        # Points within a hair of each edge, on both sides: v1 truncates the
        # cross product, so slightly-outside points count as inside.
        for k in range(4):
            a, b = quad[k], quad[(k + 1) % 4]
            normal = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)  # outward
            mid = a + rng.uniform(0.1, 0.9, size=(50, 1)) * (b - a)
            pts = np.vstack([pts, mid + 1e-4 * normal, mid - 1e-4 * normal, mid + 0.01 * normal])
        assert list(gs.in_quad(quad, pts)) == v1_inQuadrilateralCheck(quad, pts)


def test_in_quad_handles_empty_and_nan():
    quad = gs.bound(1280, 800, 0)
    assert gs.in_quad(quad, np.empty((0, 2))).shape == (0,)
    assert list(gs.in_quad(quad, [[np.nan, 10.0], [10.0, 10.0]])) == [False, True]


def test_camera_bound_undistorts_rectified_vertices_like_v1(down_flight):
    cam = down_flight.cameras["rgb_1"]
    ours = gs.camera_bound(cam, 81.5)
    v1 = v1_undistort_vertices(gs.bound(cam.width, cam.height, 81.5), cam.K, cam.D)
    assert np.max(np.abs(ours - v1)) < 0.003  # v1 stopped iterating at 0.003 px
    distorted = down_flight.cameras["wide_1"]
    assert np.array_equal(gs.camera_bound(distorted, 81.5), gs.bound(1280, 800, 81.5))


def test_in_view(down_flight):
    for camera in ("rgb_1", "wide_1"):
        pixels, mask = gs.in_view(down_flight, camera, 0, down_flight.clicks, gs.V1_BUFFER_PX)
        assert 0 < mask.sum() < len(mask)
        quad = gs.camera_bound(down_flight.cameras[camera], gs.V1_BUFFER_PX)
        assert np.array_equal(mask, gs.in_quad(quad, pixels))  # all clicks are in front

    # A point far away is out of view.
    far = down_flight.clicks[:1] + [50.0, 0.0, 0.0]
    assert not gs.in_view(down_flight, "rgb_1", 0, far, 0.0)[1][0]

    # The mirror image of a visible point through the camera center lands on
    # the same pixel but is behind the camera.
    pixels, mask = gs.in_view(down_flight, "rgb_1", 0, down_flight.clicks, 0.0)
    visible = down_flight.clicks[mask][0]
    center = down_flight.cam_to_world("rgb_1", 0)[:3, 3]
    mirror_px, mirror_mask = gs.in_view(down_flight, "rgb_1", 0, [2 * center - visible], 0.0)
    assert np.allclose(mirror_px[0], pixels[mask][0])
    assert not mirror_mask[0]

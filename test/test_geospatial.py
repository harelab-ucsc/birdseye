from collections import Counter

import cv2
import numpy as np
import pytest
from sklearn.cluster import DBSCAN
from sklearn.metrics import auc, precision_recall_curve
from sklearn.neighbors import NearestNeighbors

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


# --- v1 reference code, verbatim from v1.0.0:birdseye/birdseye.py -----------
# (dbscan_predict :78, diff :102, dbscan_filter :530 and compute_geospatial_mAP
# :555 with `self` and the plotting/printing lines at the end removed)

def v1_dbscan_predict(clustering, fit_data, new_data, eps):
    core_samples_mask = np.zeros_like(clustering.labels_, dtype=bool)
    core_samples_mask[clustering.core_sample_indices_] = True
    core_points = fit_data[core_samples_mask]
    core_labels = clustering.labels_[core_samples_mask]

    nn = NearestNeighbors(radius=eps)
    nn.fit(core_points)
    neighbors = nn.radius_neighbors(new_data, return_distance=False)

    predicted_labels = []
    for indices in neighbors:
        if len(indices) == 0:
            predicted_labels.append(-1)
        else:
            neighbor_labels = core_labels[indices]
            majority_label = Counter(neighbor_labels).most_common(1)[0][0]
            predicted_labels.append(majority_label)
    return np.array(predicted_labels)


def v1_diff_s2d(ref, test, eps=0.2, eps_predict=0.35, min_samples=10):
    ref = np.array(ref)
    if ref.shape[-2] > 2:
        ref = ref[:, :2]
    test = np.array(test)
    if test.shape[-1] > 2:
        test = test[:, :2]
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(test)
    ref_labels = v1_dbscan_predict(clustering, test, ref, eps_predict)
    hits = np.sum(ref_labels != -1)
    clusts = set(clustering.labels_) - {-1}
    print(f'{hits} ref points of {len(ref)} matched to clusters, hit ratio: {hits/len(ref)}')
    print(f' --> {len(set(ref_labels) - {-1})} clusters of {len(clusts)} total detection clusters')
    return ref_labels


def v1_dbscan_filter(points, eps=0.5, min_samples=3):
    if len(points) == 0:
        return []
    points_np = np.array(points)
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(points_np)
    labels = clustering.labels_
    clusters = []
    for label in set(labels):
        if label == -1:
            continue  # Skip noise
        cluster_points = points_np[labels == label].tolist()
        clusters.append(cluster_points)
    return clusters


def v1_compute_geospatial_mAP(detections, confidences, geotags, match_radius=0.35):
    if len(detections) == 0 or len(geotags) == 0:
        return 0.0, [], [], []
    detections = np.array(detections)
    confidences = np.array(confidences)
    sorted_idx = np.argsort(-confidences)
    detections = detections[sorted_idx]
    confidences = confidences[sorted_idx]
    matched = np.zeros(len(geotags), dtype=bool)
    y_true = []
    y_scores = []
    for det, score in zip(detections, confidences):
        dists = np.linalg.norm(geotags - det[:2], axis=1)
        match_idx = np.argmin(dists)
        if dists[match_idx] <= match_radius and not matched[match_idx]:
            y_true.append(1)
            matched[match_idx] = True
        else:
            y_true.append(0)
        y_scores.append(score)
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    ap = auc(recall, precision)
    return ap, precision, recall, thresholds


# --- synthetic detections ----------------------------------------------------

def synthetic_scene(seed):
    """40 clicks; 60% of them detected as tight clusters (some with a stray
    second cluster nearby), 10 false clusters, 60 scattered false detections.
    Detections are (E, N, h) at UTM scale with confidences."""
    rng = np.random.default_rng(seed)
    origin = np.array([584113.7441, 4093381.8420])
    clicks = origin + rng.uniform(0, 50, size=(40, 2))
    dets = []
    for c in clicks[:24]:
        dets.append(c + rng.normal(0, 0.06, size=(rng.integers(5, 25), 2)))
        if rng.random() < 0.3:
            dets.append(c + [0.3, 0.0] + rng.normal(0, 0.05, size=(12, 2)))
    for c in origin + rng.uniform(0, 50, size=(10, 2)):
        dets.append(c + rng.normal(0, 0.06, size=(15, 2)))
    dets.append(origin + rng.uniform(0, 50, size=(60, 2)))
    dets = np.vstack(dets)
    dets = np.column_stack([dets, 100.0 + rng.normal(0, 0.1, len(dets))])
    conf = rng.uniform(0.03, 1.0, len(dets))
    conf[5] = conf[6]  # a tie
    return clicks, dets, conf


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("eps, eps_predict, min_samples", [(0.2, 0.35, 10), (0.2, 0.05, 10), (0.5, 0.35, 3)])
def test_s2d_matches_v1_diff(capsys, seed, eps, eps_predict, min_samples):
    clicks, dets, _ = synthetic_scene(seed)
    ref_labels = v1_diff_s2d(clicks, dets, eps, eps_predict, min_samples)
    line1, line2 = capsys.readouterr().out.splitlines()
    hits, n_ref = int(line1.split()[0]), int(line1.split()[4])
    ratio = float(line1.split("hit ratio: ")[1])
    matched, n_clusters = int(line2.split()[1]), int(line2.split()[4])

    res = gs.s2d(clicks, dets, eps, eps_predict, min_samples)
    assert np.array_equal(res["click_labels"], ref_labels)
    assert (res["hits"], res["n_clicks"], res["recall"]) == (hits, n_ref, ratio)
    assert (res["matched_clusters"], res["n_clusters"]) == (matched, n_clusters)
    assert res["gmcf"] == matched / n_clusters
    assert 0 < res["recall"] < 1 and 0 < res["gmcf"] < 1


def test_s2d_edge_cases():
    clicks = np.array([[0.0, 0.0], [5.0, 5.0]])
    none = gs.s2d(clicks, np.empty((0, 3)))
    assert (none["recall"], none["gmcf"], none["n_clusters"]) == (0.0, 0.0, 0)
    sparse = gs.s2d(clicks, [[0.0, 0.0, 1.0], [0.05, 0.0, 1.0]])  # no core samples
    assert list(sparse["click_labels"]) == [-1, -1] and sparse["recall"] == 0.0
    with pytest.raises(ValueError):
        gs.s2d([], [[0.0, 0.0]])


@pytest.mark.parametrize("seed", [0, 1])
def test_dbscan_filter_matches_v1(seed):
    _, dets, _ = synthetic_scene(seed)
    ours = gs.dbscan_filter(dets, eps=0.2, min_samples=10)
    v1 = v1_dbscan_filter(dets.tolist(), eps=0.2, min_samples=10)
    assert sorted(map(lambda c: sorted(map(tuple, c.tolist())), ours)) == sorted(
        map(lambda c: sorted(map(tuple, c)), v1)
    )
    assert gs.dbscan_filter([]) == []


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_geospatial_ap_matches_v1(seed):
    clicks, dets, conf = synthetic_scene(seed)
    ap, _, _, _ = v1_compute_geospatial_mAP(dets, conf, clicks, 0.35)
    res = gs.geospatial_ap(dets, conf, clicks, 0.35)
    assert res["ap_v1"] == ap
    assert res["tp"].sum() <= 24 and 0 < res["ap101"] < 1


def test_ap101_counts_missed_clicks_and_v1_ap_does_not():
    clicks = np.column_stack([np.arange(10.0) * 10, np.zeros(10)])
    perfect = gs.geospatial_ap(clicks, np.linspace(1, 0.5, 10), clicks)
    assert perfect["ap101"] == 1.0 and perfect["ap_v1"] == 1.0
    half = gs.geospatial_ap(clicks[:5], np.linspace(1, 0.5, 5), clicks)
    assert half["ap101"] == pytest.approx(51 / 101)  # recall levels 0..0.5 at precision 1
    assert half["ap_v1"] == 1.0
    # Greedy: a second detection on an already matched click is a false positive.
    dup = gs.geospatial_ap(np.vstack([clicks[:1], clicks[:1]]), [0.9, 0.8], clicks)
    assert list(dup["tp"]) == [True, False]
    assert np.isnan(gs.geospatial_ap([[500.0, 500.0]], [0.9], clicks)["ap_v1"])

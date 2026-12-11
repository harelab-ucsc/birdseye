import importlib.util
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from birdseye.cnn import detect
from birdseye.cnn.tile_inference import heatmap_detections, postprocess_heatmap
from birdseye.evaluation import geospatial as gs
from birdseye.geometry import conventions
from birdseye.labels import Labels, read_labels, write_detections
from conftest import write_flight_db

# --- reference code -----------------------------------------------------------
# birdseye_CNN_data/run_detector.py (sha256 ea2f4ea6...), verbatim, constants
# inlined: the code that produced the published detections.


def rd_detections_from_heatmap(hm, thresh, MIN_AREA=10):
    blur = cv2.GaussianBlur(hm, (5, 5), sigmaX=1)
    _, binary = cv2.threshold(blur, thresh, 1.0, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours((binary * 255).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) <= MIN_AREA:
            continue
        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        mask = np.zeros(hm.shape, np.uint8)
        cv2.drawContours(mask, [c], -1, 1, -1)
        out.append((cx, cy, float(blur[mask == 1].max())))
    return out


def rd_inner_bound(res, NOISE_PX=81.5):
    w, h = res
    return np.array([[NOISE_PX, NOISE_PX], [w - NOISE_PX, NOISE_PX],
                     [w - NOISE_PX, h - NOISE_PX], [NOISE_PX, h - NOISE_PX]])


def rd_inside(pt, poly):
    x, y = pt[0], pt[1]
    s = None
    for i in range(4):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % 4]
        c = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if c == 0:
            continue
        if s is None:
            s = c > 0
        elif (c > 0) != s:
            return False
    return True


def v1_postprocess_heatmap(heatmap, blur=True, thresh=0.5, min_area=10):
    """birdseye/cnn/tile_inference.py before this change."""
    if blur:
        heatmap = cv2.GaussianBlur(heatmap, (5, 5), sigmaX=1)
    _, binary = cv2.threshold(heatmap, thresh, 1.0, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours((binary * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        if cv2.contourArea(cnt) > min_area:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                detections.append((cx, cy))
    return detections, binary


def blobby_heatmap(seed, shape=(400, 640)):
    """Gaussian blobs of varied size and height, some touching, some tiny."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    hm = np.zeros(shape, np.float32)
    for _ in range(40):
        cy, cx = rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
        s, a = rng.uniform(1.0, 8.0), rng.uniform(0.02, 0.9)
        hm += (a * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))).astype(np.float32)
    return hm + rng.uniform(0, 0.01, shape).astype(np.float32)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("thresh", [0.03, 0.08, 0.3])
def test_heatmap_detections_match_run_detector(seed, thresh):
    hm = blobby_heatmap(seed)
    centers, conf, _ = heatmap_detections(hm, thresh)
    reference = rd_detections_from_heatmap(hm, thresh)
    assert len(reference) > 3
    assert [(x, y, c) for (x, y), c in zip(centers, conf)] == reference
    old, old_binary = v1_postprocess_heatmap(hm, thresh=thresh)
    new, new_binary = postprocess_heatmap(hm, thresh=thresh)
    assert new == old and np.array_equal(new_binary, old_binary)


def test_detector_bound_matches_run_detector():
    w, h = 1920, 1200
    quad = gs.detector_bound(w, h, 81.5)
    assert np.array_equal(quad, rd_inner_bound((w, h)))
    xs = np.r_[0:120, w - 120:w + 2]
    ys = np.r_[0:120, h - 120:h + 2]
    pts = np.array([(x, y) for x in xs for y in ys] + [(81.5, 600.0), (w - 81.5, 10.0), (500.25, h - 81.5)])
    assert list(gs.in_quad(quad, pts, truncate=False)) == [rd_inside(p, quad) for p in pts]


class RedChannelModel:
    """Stands in for the CNN: each tile's heatmap is its first channel / 255."""

    def predict(self, tiles, batch_size=32, verbose="auto"):
        return np.asarray(tiles, dtype=np.float32)[..., :1] / 255.0


def red_disk_image(path, center, radius=8):
    """BGR file with a red disk (red is channel 0 after BGR -> RGB)."""
    image = np.zeros((800, 1280, 3), np.uint8)
    cv2.circle(image, center, radius, (0, 0, 255), -1)  # BGR red
    cv2.imwrite(str(path), image)


def flight_with_images(flight, camera, directory, center):
    paths = []
    for i in range(len(flight.frames[camera])):
        paths.append(str(directory / f"{camera}_{i}.png"))
        red_disk_image(paths[-1], center)
    return replace(flight, frames={**flight.frames, camera: replace(flight.frames[camera], image_path=paths)})


def test_detect_flight_channel_order(tmp_path, down_flight):
    flight = flight_with_images(down_flight, "rgb_1", tmp_path, (600, 300))
    found = detect.detect_flight(flight, "rgb_1", RedChannelModel(), [0, 1], 0.5, gs.V1_BUFFER_PX)
    assert list(found.frame_idx) == [0, 1]
    assert np.allclose(found.xy, [600, 300], atol=1) and np.all(found.value > 0.9)
    as_published = detect.detect_flight(flight, "rgb_1", RedChannelModel(), [0, 1], 0.5, gs.V1_BUFFER_PX, bgr=True)
    assert len(as_published) == 0  # red is channel 2 in BGR


def test_detect_flight_remaps_unrectified_images(tmp_path, down_flight):
    center = (950, 520)  # off center, where the distortion moves it by ~14 px (tiles cover y < 612)
    flight = flight_with_images(down_flight, "wide_1", tmp_path, center)
    found = detect.detect_flight(flight, "wide_1", RedChannelModel(), [0], 0.5, gs.V1_BUFFER_PX)
    cam = flight.cameras["wide_1"]
    expected = conventions.undistort_pixels(cam.K, cam.D, [center])[0]
    assert np.linalg.norm(expected - center) > 10
    assert np.allclose(found.xy[0], expected, atol=1.5)


def test_write_detections_format(tmp_path):
    dets = Labels(np.array([3, 3]), ["/a/b.png", "/a/b.png"], np.array([[610.0, 675.0], [1.0, 2.0]]),
                  np.array([0.1106084, 0.0867163]))
    write_detections(tmp_path / "d.txt", dets)
    assert (tmp_path / "d.txt").read_text() == "3 /a/b.png 610,675,0.110608\n3 /a/b.png 1,2,0.086716\n"
    assert np.array_equal(read_labels(tmp_path / "d.txt").xy, dets.xy)
    with pytest.raises(ValueError):
        write_detections(tmp_path / "e.txt", replace(dets, xy=dets.xy + 0.5))


def detections_on_clicks(flight, camera, frames, extra_world=None):
    """Integer-pixel detections at every in-view click in every frame, plus
    optional extra world points (false detections)."""
    idx, paths, xy = [], [], []
    for i in frames:
        pts = gs.clicks_on_ground(flight, camera, i, np.arange(len(flight.clicks)))
        if extra_world is not None:
            pts = np.vstack([pts, np.column_stack([extra_world, np.full(len(extra_world), pts[0, 2])])])
        pixels, visible = gs.in_view(flight, camera, i, pts, gs.V1_BUFFER_PX, bound="detector")
        idx += [i] * int(visible.sum())
        paths += [flight.frames[camera].image_path[i]] * int(visible.sum())
        xy.append(np.round(pixels[visible]))
    xy = np.vstack(xy)
    return Labels(np.array(idx), paths, xy, np.linspace(1.0, 0.1, len(xy)))


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_score_detections(tmp_path, down_flight):
    script = load_script("score_detections")
    frames = [0, 1, 2, 3]
    clicks = np.arange(len(down_flight.clicks))
    perfect = detections_on_clicks(down_flight, "rgb_1", frames)
    # min_samples 1: a click seen in a single frame still forms a cluster.
    r = script.score(down_flight, "rgb_1", perfect, frames, clicks, gs.V1_BUFFER_PX, "detector", 0.2, 1, 0.2, 0.35)
    assert 0 < r["clicks_in_view"] < r["clicks"]
    assert r["recall"] == 1.0 and r["gmcf"] == 1.0
    # min_samples 2: clicks seen in one frame only are DBSCAN noise.
    r2 = script.score(down_flight, "rgb_1", perfect, frames, clicks, gs.V1_BUFFER_PX, "detector", 0.2, 2, 0.2, 0.35)
    assert r2["recall"] < 1.0 and r2["gmcf"] == 1.0

    false = np.array([[584113.7441 + 1.5, 4093381.8420 + 1.5]])  # between grid clicks (3 m apart)
    noisy = detections_on_clicks(down_flight, "rgb_1", frames, extra_world=false)
    r = script.score(down_flight, "rgb_1", noisy, frames, clicks, gs.V1_BUFFER_PX, "detector", 0.2, 1, 0.2, 0.35)
    assert r["recall"] == 1.0 and r["gmcf"] == (r["clusters"] - 1) / r["clusters"]

    write_flight_db(down_flight, tmp_path)
    write_detections(tmp_path / "dets.txt", perfect)
    assert script.main([str(tmp_path), str(tmp_path / "dets.txt"), "--camera", "rgb_1", "--bound", "detector",
                        "--min-samples", "1", "--eps-predict", "0.2", "--json", str(tmp_path / "s.json")]) == 0
    assert '"recall": 1.0' in (tmp_path / "s.json").read_text()

from dataclasses import replace

import cv2
import numpy as np
import pytest

from birdseye.evaluation.projection_check import apriltag_residuals, summarize, v1_detector
from birdseye.evaluation.geospatial import clicks_on_ground
from conftest import E, N

pytest.importorskip("pupil_apriltags")

TAG = 8
MARKER_PX = 80


def flight_with_rendered_tag(flight, directory, offset_px=(0.0, 0.0)):
    """Add an AprilTag click and render the tag, centered on its projection
    (plus ``offset_px``), into a white image per frame of rgb_1. Also returns
    where each tag's center really is relative to its projection (the paste
    is at whole pixels)."""
    flight = replace(
        flight,
        clicks=np.vstack([flight.clicks, [E + 0.5, N + 0.4, 0.0]]),
        click_tags=np.append(flight.click_tags, TAG),
    )
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 3, MARKER_PX)
    paths, pasted = [], []
    for i in range(len(flight.frames["rgb_1"])):
        center, _ = flight.project("rgb_1", i, clicks_on_ground(flight, "rgb_1", i, [len(flight.clicks) - 1]))
        x0, y0 = np.round(center[0] + offset_px - (MARKER_PX - 1) / 2).astype(int)
        image = np.full((800, 1280), 255, np.uint8)
        pasted.append(np.array([x0, y0]) + (MARKER_PX - 1) / 2 - center[0])
        image[y0:y0 + MARKER_PX, x0:x0 + MARKER_PX] = marker
        paths.append(str(directory / f"rgb_1_{i}.png"))
        cv2.imwrite(paths[-1], image)
    frames = replace(flight.frames["rgb_1"], image_path=paths)
    return replace(flight, frames={**flight.frames, "rgb_1": frames}), np.array(pasted)


def test_tags_on_their_projection_are_found_where_they_were_pasted(tmp_path, down_flight):
    flight, pasted = flight_with_rendered_tag(down_flight, tmp_path)
    matches = apriltag_residuals(flight, "rgb_1", range(4), TAG, 81.5, v1_detector())
    summary = summarize(matches)
    assert summary["matches"] == 4 and summary["frames"] == 4
    residuals = np.array([m["residual_px"] for m in matches])
    # What is left is the detector's sub-pixel convention (< 0.5 px here).
    assert np.max(np.abs(residuals - pasted)) < 0.5
    assert summary["ground_error_m"]["max"] < 0.02  # ~14 mm/px at 12.5 m


def test_an_offset_tag_shows_its_offset(tmp_path, down_flight):
    flight, _ = flight_with_rendered_tag(down_flight, tmp_path, offset_px=(20.0, -10.0))
    matches = apriltag_residuals(flight, "rgb_1", range(4), TAG, 81.5, v1_detector())
    residuals = np.array([m["residual_px"] for m in matches])
    assert len(matches) == 4
    assert np.allclose(residuals, [20.0, -10.0], atol=1.0)
    assert not apriltag_residuals(flight, "rgb_1", range(4), TAG, 81.5, v1_detector(), match_px=10.0)


def test_no_apriltag_clicks_reads_no_images(down_flight):
    assert apriltag_residuals(down_flight, "rgb_1", range(4), TAG, 81.5, v1_detector()) == []
    assert summarize([]) == {"matches": 0}

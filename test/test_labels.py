import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from birdseye import flightdb
from birdseye.labels import (
    Labels,
    check_labels,
    click_distances,
    labelled_frames,
    labels_from_flight,
    read_labels,
    resolve_frames,
    target_clicks,
    write_labels,
)
from conftest import write_flight_db


def labels_from_clicks(flight, camera):
    """Every frame, every click, v1 buffer."""
    return labels_from_flight(flight, camera, range(len(flight.frames[camera])), target_clicks(flight))


def test_write_read_round_trip_is_exact(tmp_path):
    labels = Labels(
        frame_idx=np.array([0, 7, 7]),
        image_path=["/a/img 0.png", "/a/img7.png", "/a/img7.png"],
        xy=np.array([[0.1 + 0.2, 1e-17], [512.3456789012345, 799.0], [-3.5, 1e6 / 3]]),
        value=np.array([1.0, 0.123456789, 2.0 / 3]),
    )
    write_labels(tmp_path / "labels.txt", labels)
    back = read_labels(tmp_path / "labels.txt")
    assert np.array_equal(back.frame_idx, labels.frame_idx)
    assert back.image_path == labels.image_path
    assert np.array_equal(back.xy, labels.xy) and np.array_equal(back.value, labels.value)


def test_reads_v1_lines_and_rejects_malformed(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text(
        "12 /home/mwmaster/flight/2025-05-21-12-00-00.123456.jpg 1023.7512345,611.02,1.0\n\n"
        "13 /home/mwmaster/flight/2025-05-21-12-00-00.223456.jpg 5.5,6.25,1.0\n"
    )
    labels = read_labels(path)
    assert list(labels.frame_idx) == [12, 13]
    assert np.array_equal(labels.xy, [[1023.7512345, 611.02], [5.5, 6.25]])
    path.write_text("12 /a.png 1.0,2.0,1.0\n13 /b.png 1.0\n")
    with pytest.raises(ValueError, match=r"labels.txt:2"):
        read_labels(path)


@pytest.mark.parametrize("camera", ["rgb_1", "wide_1"])
def test_labels_made_from_clicks_back_project_onto_them(down_flight, camera):
    labels = labels_from_clicks(down_flight, camera)
    assert len(labels) > 10
    assert check_labels(down_flight, camera, labels) < 1e-6


def test_a_shifted_label_is_off_by_its_ground_distance(down_flight):
    labels = labels_from_clicks(down_flight, "rgb_1")
    xy = labels.xy.copy()
    xy[0, 0] += 10.0  # 10 px at ~12.5 m with fx ~894: ~0.14 m
    d = click_distances(down_flight, "rgb_1", Labels(labels.frame_idx, labels.image_path, xy, labels.value))
    assert 0.12 < d[0] < 0.16
    assert np.max(d[1:]) < 1e-6


def test_label_for_another_image_is_refused(down_flight):
    labels = labels_from_clicks(down_flight, "rgb_1")
    paths = list(labels.image_path)
    paths[0] = "/data/flight/some_other_image.png"
    with pytest.raises(ValueError, match="some_other_image"):
        click_distances(down_flight, "rgb_1", Labels(labels.frame_idx, paths, labels.xy, labels.value))


def test_v1_frame_rules(down_flight):
    f = down_flight.frames["rgb_1"]
    rtk = f.rtk_status.copy()
    rtk[1] = 2  # RTK float
    radalt = f.radalt.copy()
    radalt[2] = 2.9  # below v1's 3.0 m (tilt correction only lowers it)
    flight = replace(down_flight, frames={**down_flight.frames, "rgb_1": replace(f, rtk_status=rtk, radalt=radalt)})
    assert labelled_frames(flight, "rgb_1") == [0, 3]
    assert labelled_frames(flight, "rgb_1", require_rtk_fix=False) == [0, 1, 3]
    assert labelled_frames(flight, "rgb_1", min_altitude=2.0) == [0, 2, 3]


def test_clicks_are_placed_on_the_radar_ground_plane(down_flight):
    """As in v1, the surveyed click heights are ignored."""
    raised = replace(down_flight, clicks=down_flight.clicks + [0.0, 0.0, 5.0])
    a, b = labels_from_clicks(down_flight, "rgb_1"), labels_from_clicks(raised, "rgb_1")
    assert np.array_equal(a.xy, b.xy) and np.array_equal(a.frame_idx, b.frame_idx)


def test_tag_selection(down_flight):
    tags = np.arange(len(down_flight.clicks)) % 3
    flight = replace(down_flight, click_tags=tags)
    assert np.array_equal(target_clicks(flight), np.arange(len(tags)))
    assert np.array_equal(target_clicks(flight, [0, 2]), np.flatnonzero(tags != 1))


def test_rectified_pixels_are_a_different_frame(down_flight):
    rectified = down_flight.with_rectified_pixels()
    labels = labels_from_clicks(rectified, "wide_1")
    assert check_labels(rectified, "wide_1", labels) < 1e-6
    assert check_labels(down_flight, "wide_1", labels) > 0.01  # read as distorted pixels: wrong


def test_labels_from_db_script(tmp_path, down_flight):
    write_flight_db(down_flight, tmp_path)
    path = Path(__file__).resolve().parents[1] / "scripts" / "labels_from_db.py"
    spec = importlib.util.spec_from_file_location("labels_from_db", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    assert script.main([str(tmp_path), "--camera", "wide_1"]) == 0
    written = read_labels(tmp_path / "labels_wide_1.txt")
    expected = labels_from_clicks(flightdb.load_flight(tmp_path), "wide_1")
    assert np.array_equal(written.xy, expected.xy) and written.image_path == expected.image_path
    assert not (tmp_path / "labels_rgb_1.txt").exists()
    assert not (tmp_path / "projection_check.json").exists()


def test_unknown_frame_indices_are_resolved_by_image_name(tmp_path, down_flight):
    labels = labels_from_clicks(down_flight, "rgb_1")
    write_labels(tmp_path / "a.txt", replace(labels, frame_idx=np.full(len(labels), -1)))
    write_labels(tmp_path / "a.txt", replace(labels, frame_idx=np.full(len(labels), -1)), append=True)
    unresolved = read_labels(tmp_path / "a.txt")
    assert len(unresolved) == 2 * len(labels)
    with pytest.raises(ValueError, match="resolve_frames"):
        check_labels(down_flight, "rgb_1", unresolved)
    resolved = resolve_frames(down_flight, "rgb_1", unresolved)
    assert np.array_equal(resolved.frame_idx[: len(labels)], labels.frame_idx)
    assert check_labels(down_flight, "rgb_1", resolved) < 1e-6
    with pytest.raises(ValueError, match="not in the flight"):
        resolve_frames(down_flight, "rgb_1", replace(labels, image_path=["/x/other.png"] * len(labels)))

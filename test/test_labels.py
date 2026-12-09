import numpy as np
import pytest

from birdseye.evaluation import geospatial as gs
from birdseye.labels import Labels, check_labels, click_distances, read_labels, write_labels


def labels_from_clicks(flight, camera):
    """Project the clicks into every frame and keep those in view (what
    labels_from_db will do)."""
    idx, paths, xy = [], [], []
    for i in range(len(flight.frames[camera])):
        pixels, mask = gs.in_view(flight, camera, i, flight.clicks, gs.V1_BUFFER_PX)
        idx += [i] * int(mask.sum())
        paths += [flight.frames[camera].image_path[i]] * int(mask.sum())
        xy.append(pixels[mask])
    xy = np.vstack(xy)
    return Labels(np.array(idx), paths, xy, np.ones(len(xy)))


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

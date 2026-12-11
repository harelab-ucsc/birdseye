"""Label and detection files, label generation from clicks, and the label
self-check.

One line per point, as written by v1 ``annotate``
(v1.0.0:birdseye/birdseye.py:698-724)::

    <frame_idx> <image_path> <x>,<y>,<value>

``frame_idx`` is the row index in the camera's images table (the frame index
of ``birdseye.flightdb``), ``x, y`` are pixels of the stored image, and
``value`` is 1.0 for labels or the detector confidence for detections. Floats
are written with ``repr`` so that a write/read round trip is exact.
"""

import os
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from birdseye.evaluation.geospatial import V1_BUFFER_PX, clicks_on_ground, in_view

# v1 labelled only above this tilt-corrected radar altitude (m).
V1_MIN_ALTITUDE = 3.0
RTK_FIX = 3


@dataclass(frozen=True)
class Labels:
    frame_idx: np.ndarray  # (N,) int
    image_path: list  # N paths
    xy: np.ndarray  # (N,2) pixels
    value: np.ndarray  # (N,)

    def __len__(self):
        return len(self.image_path)


def read_labels(path):
    """Read a label or detection file. Blank lines are skipped."""
    frame_idx, image_path, rows = [], [], []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                idx, rest = line.split(maxsplit=1)
                img, vals = rest.rsplit(maxsplit=1)  # the path may contain spaces
                x, y, value = (float(v) for v in vals.split(","))
                frame_idx.append(int(idx))
            except ValueError:
                raise ValueError(f"{path}:{lineno}: expected 'frame_idx image_path x,y,value', got {line!r}")
            image_path.append(img)
            rows.append((x, y, value))
    rows = np.array(rows, dtype=np.float64).reshape(-1, 3)
    return Labels(np.array(frame_idx, dtype=np.int64), image_path, rows[:, :2], rows[:, 2])


def write_labels(path, labels, append=False):
    """Write ``labels`` to ``path`` (overwriting it, or appending)."""
    with open(path, "a" if append else "w") as f:
        for idx, img, (x, y), value in zip(labels.frame_idx, labels.image_path, labels.xy, labels.value):
            f.write(f"{int(idx)} {img} {float(x)!r},{float(y)!r},{float(value)!r}\n")


def resolve_frames(flight, camera, labels):
    """``labels`` with each frame index set from its image file name (for
    files written with unknown indices, -1). ValueError for an image that is
    not in the flight."""
    index = {os.path.basename(p): i for i, p in enumerate(flight.frames[camera].image_path)}
    missing = [p for p in labels.image_path if os.path.basename(p) not in index]
    if missing:
        raise ValueError(f"{len(missing)} rows name images not in the flight, e.g. {missing[0]}")
    frame_idx = np.array([index[os.path.basename(p)] for p in labels.image_path], dtype=np.int64)
    return Labels(frame_idx, labels.image_path, labels.xy, labels.value)


def write_detections(path, labels):
    """Write detections (integer pixel centroids) to ``path`` (overwriting it),
    in the published detection files' format ``fi img x,y,conf`` with six
    decimals (birdseye_CNN_data/run_detector.py)."""
    if not np.array_equal(labels.xy, np.round(labels.xy)):
        raise ValueError("detection pixels must be integers")
    with open(path, "w") as f:
        for idx, img, (x, y), value in zip(labels.frame_idx, labels.image_path, labels.xy, labels.value):
            f.write(f"{int(idx)} {img} {int(x)},{int(y)},{value:.6f}\n")


def labelled_frames(flight, camera, min_altitude=V1_MIN_ALTITUDE, require_rtk_fix=True):
    """Frame indices that get labels, by v1's rules: RTK fix and
    tilt-corrected radar altitude above ``min_altitude``
    (v1 ``autoProcess`` :1190, ``annotator`` :660)."""
    frames = flight.frames[camera]
    return [
        i
        for i in range(len(frames))
        if (not require_rtk_fix or frames.rtk_status[i] == RTK_FIX)
        and flight.radar_altitude(camera, i) > min_altitude
    ]


def target_clicks(flight, tags=None):
    """Indices of the clicks to label: all of them (as v1), or those whose
    tag is in ``tags``. Tags have no fixed meaning; each campaign defines its
    own."""
    if tags is None:
        return np.arange(len(flight.clicks))
    return np.flatnonzero(np.isin(flight.click_tags, list(tags)))


def labels_from_flight(flight, camera, frames, click_idx, buffer_px=V1_BUFFER_PX, ground=None):
    """Labels for ``camera``: in each frame of ``frames``, the clicks of
    ``click_idx`` that are ``in_view`` on the ground (radar plane, or the
    ``ground`` backend; see ``geospatial.clicks_on_ground``), with value
    1.0, in frame order and then click order (as v1 ``autoProcess``)."""
    idx, paths, xy = [], [], [np.empty((0, 2))]
    for i in frames:
        clicks = clicks_on_ground(flight, camera, i, click_idx, ground)
        pixels, visible = in_view(flight, camera, i, clicks, buffer_px, ground=ground)
        n = int(visible.sum())
        idx += [i] * n
        paths += [flight.frames[camera].image_path[i]] * n
        xy.append(pixels[visible])
    xy = np.vstack(xy)
    return Labels(np.array(idx, dtype=np.int64), paths, xy, np.ones(len(xy)))


def to_ground(flight, camera, labels, frames=None, ground=None):
    """World points (N,3): each row back-projected onto its frame's radar
    ground plane, or onto the ``ground`` backend (``Flight.backproject``).

    Rows whose frame is not in ``frames`` (if given), and rays that miss the
    plane, are NaN. Raises ValueError if a row's image is not the image stored
    at its frame index (compared by file name, since older files carry other
    directories).
    """
    stored_paths = flight.frames[camera].image_path
    keep = None if frames is None else set(frames)
    world = np.full((len(labels), 3), np.nan)
    for i in np.unique(labels.frame_idx):
        if i < 0:
            raise ValueError("rows with an unknown frame index (-1): use resolve_frames first")
        rows = np.flatnonzero(labels.frame_idx == i)
        stored = os.path.basename(stored_paths[i])
        for r in rows:
            if os.path.basename(labels.image_path[r]) != stored:
                raise ValueError(f"row for frame {i} names {labels.image_path[r]}, the database has {stored}")
        if keep is None or i in keep:
            world[rows] = flight.backproject(camera, i, labels.xy[rows], ground)
    return world


def click_distances(flight, camera, labels, ground=None):
    """Horizontal distance (m, (N,)) from each back-projected label
    (``to_ground``) to the nearest click; NaN where a ray misses."""
    if len(flight.clicks) == 0:
        raise ValueError("the flight has no clicks")
    world = to_ground(flight, camera, labels, ground=ground)
    distance = np.full(len(labels), np.nan)
    hit = ~np.isnan(world[:, 0])
    distance[hit] = cKDTree(flight.clicks[:, :2]).query(world[hit, :2])[0]
    return distance


def check_labels(flight, camera, labels, ground=None):
    """Largest ``click_distances`` (m); 0.0 without labels, NaN if any ray missed.

    Labels made by projecting the clicks back-project onto them, so this is
    ~0 (float rounding; Open3D raycasts in float32) for a consistent flight
    database and label file, given the ``ground`` the labels were made with.
    """
    if len(labels) == 0:
        return 0.0
    return float(np.max(click_distances(flight, camera, labels, ground)))

"""Label and detection files, and the label self-check.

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


def write_labels(path, labels):
    """Write ``labels`` to ``path`` (overwriting it)."""
    with open(path, "w") as f:
        for idx, img, (x, y), value in zip(labels.frame_idx, labels.image_path, labels.xy, labels.value):
            f.write(f"{int(idx)} {img} {float(x)!r},{float(y)!r},{float(value)!r}\n")


def click_distances(flight, camera, labels):
    """Horizontal distance (m, (N,)) from each back-projected label to the
    nearest click.

    Each label pixel is back-projected onto its frame's radar ground plane
    (``Flight.backproject``). A label whose ray misses the plane gives NaN.
    Raises ValueError if a label's image is not the image stored at its frame
    index (compared by file name, since v1 label files carry old directories).
    """
    if len(flight.clicks) == 0:
        raise ValueError("the flight has no clicks")
    frames = flight.frames[camera]
    world = np.full((len(labels), 3), np.nan)
    for i in np.unique(labels.frame_idx):
        rows = np.flatnonzero(labels.frame_idx == i)
        stored = os.path.basename(frames.image_path[i])
        for r in rows:
            if os.path.basename(labels.image_path[r]) != stored:
                raise ValueError(f"label for frame {i} names {labels.image_path[r]}, the database has {stored}")
        world[rows] = flight.backproject(camera, i, labels.xy[rows])
    distance = np.full(len(labels), np.nan)
    hit = ~np.isnan(world[:, 0])
    distance[hit] = cKDTree(flight.clicks[:, :2]).query(world[hit, :2])[0]
    return distance


def check_labels(flight, camera, labels):
    """Largest ``click_distances`` (m); 0.0 without labels, NaN if any ray missed.

    Labels made by projecting the clicks back-project onto them, so this is
    ~0 (float rounding) for a consistent flight database and label file.
    """
    if len(labels) == 0:
        return 0.0
    return float(np.max(click_distances(flight, camera, labels)))

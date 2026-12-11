"""Read and write convention-2 flight databases (``flight_data.db``).

The tables and columns keep the v1 names (``dbConnector.boot`` in v1.0.0), so
the file still opens in any SQLite tool. What convention 2 changes:

* One images table per camera, ``<camera>_images_flight_data``.
* ``x, y, z`` = easting, northing, WGS84 height of the INS (same as v1).
* ``q, u, a, t`` = the INS ``qn2b`` quaternion as (x, y, z, w), i.e. INS body
  -> NED. v1 stored a swapped/negated quaternion here.
* ``parameters_flight_data`` has one row per camera. ``extrinsics`` is
  T_cam_ins (camera -> INS body, OpenCV camera frame), 16 numbers row-major.
  v1 stored a different camera convention plus a date-keyed boresight.
* ``meta_flight_data`` (new) holds ``convention = 2`` and per-flight facts.
  Its absence marks a v1 database, which ``load_flight`` refuses.

List-valued parameters are stored as JSON text, which round-trips floats
exactly. The frame index ``i`` of a camera is the row's position in that
camera's images table ordered by rowid (insertion order); label files use it.

Images live next to the database. ``save_loc`` keeps the path they were
written to at capture time; ``CameraFrames.image_path`` is the database's
directory joined with that file name, so a copied or synced flight directory
stays usable.

Writers do not commit; the caller decides the transaction boundary.

See ``birdseye.geometry.conventions`` for the frame definitions.
"""

import json
import re
import sqlite3
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from birdseye.geometry import conventions

DB_FILENAME = "flight_data.db"
CONVENTION = "2"

_SUFFIX = "flight_data"
_META = f"meta_{_SUFFIX}"
_PARAMETERS = f"parameters_{_SUFFIX}"
_CLICKS = f"clicks_{_SUFFIX}"
_INS_DATA = f"ins_data_{_SUFFIX}"

_IMAGE_COLUMNS = (
    "x REAL, y REAL, z REAL, q REAL, u REAL, a REAL, t REAL, "
    "rtk_status INTEGER, ins_status INTEGER, radalt REAL, save_loc TEXT UNIQUE, "
    "cam_time1 REAL, cam_time2 REAL, ins_time1 REAL, ins_time2 REAL"
)
_CAMERA_NAME = re.compile(r"^[A-Za-z0-9_]+$")  # camera names become table names


class LegacyDatabaseError(RuntimeError):
    """The database is not convention 2 (no meta table, or another version)."""


def images_table(camera):
    """Name of a camera's images table. Camera names become SQL identifiers,
    so only letters, digits and underscores are accepted."""
    if not _CAMERA_NAME.match(camera):
        raise ValueError(f"camera name {camera!r} is not a valid table name")
    return f"{camera}_images_{_SUFFIX}"


@dataclass(frozen=True)
class CameraModel:
    name: str
    K: np.ndarray  # 3x3, zero skew
    D: np.ndarray  # plumb-bob [k1, k2, p1, p2, k3]
    T_cam_ins: np.ndarray  # 4x4, camera -> INS body
    width: int
    height: int
    rectified: bool  # True: images are undistorted, so ignore D when projecting


@dataclass(frozen=True)
class CameraFrames:
    """One camera's images table, one array entry per frame index."""

    enh: np.ndarray  # (N,3) INS easting, northing, WGS84 height
    quat_xyzw: np.ndarray  # (N,4) qn2b, INS body -> NED
    radalt: np.ndarray  # (N,) raw radar slant range
    rtk_status: np.ndarray  # (N,)
    ins_status: np.ndarray  # (N,)
    image_path: list  # N absolute paths (save_loc)
    times: np.ndarray  # (N,4) cam_time1, cam_time2, ins_time1, ins_time2

    def __len__(self):
        return len(self.image_path)


@dataclass(frozen=True)
class Flight:
    path: Path
    meta: dict
    cameras: dict  # name -> CameraModel
    frames: dict  # name -> CameraFrames
    clicks: np.ndarray  # (M,3) easting, northing, WGS84 height
    click_tags: np.ndarray  # (M,)

    def ins_to_ned(self, camera, i):
        """T_ins_ned for frame ``i`` of ``camera``."""
        f = self.frames[camera]
        east, north, height = f.enh[i]
        return conventions.ins_to_ned(north, east, -height, f.quat_xyzw[i])

    def cam_to_world(self, camera, i):
        """T_cam_world (camera pose) for frame ``i`` of ``camera``."""
        T_ins_world = conventions.ins_to_world(self.ins_to_ned(camera, i))
        return conventions.cam_to_world(T_ins_world, self.cameras[camera].T_cam_ins)

    def radar_altitude(self, camera, i):
        """Tilt-corrected radar altitude (m) of frame ``i`` of ``camera``."""
        return conventions.radar_altitude(self.ins_to_ned(camera, i), self.frames[camera].radalt[i])

    def ground_z(self, camera, i):
        """Radar flat-ground height under frame ``i`` of ``camera``."""
        return conventions.ground_z(
            self.cam_to_world(camera, i),
            self.ins_to_ned(camera, i),
            self.frames[camera].radalt[i],
        )

    def with_rectified_pixels(self):
        """This flight with every camera marked rectified.

        Use it for pixels in v1's rectified frame: v1 remapped each raw image
        in memory and labelled the result, so v1 label files of unrectified
        2025 images are in rectified coordinates.
        """
        cameras = {name: replace(cam, rectified=True) for name, cam in self.cameras.items()}
        return replace(self, cameras=cameras)

    def project(self, camera, i, points):
        """World points (N,3) -> pixels of the stored image of frame ``i`` and
        an in-front mask. Distortion is applied unless the images are rectified."""
        cam = self.cameras[camera]
        D = None if cam.rectified else cam.D
        return conventions.project(cam.K, self.cam_to_world(camera, i), points, D=D)

    def backproject(self, camera, i, pixels, ground=None):
        """Pixels of the stored image of frame ``i`` -> world points (N,3) on
        the ground (NaN where a ray misses it).

        ``ground`` None is frame ``i``'s radar flat-ground plane (v1). Otherwise
        it is a geometry backend (``birdseye.camera.projection_models``, e.g.
        ``MeshBackend``) and each ray stops at its first hit.
        """
        cam = self.cameras[camera]
        T_ins_ned = self.ins_to_ned(camera, i)
        T_cam_world = conventions.cam_to_world(conventions.ins_to_world(T_ins_ned), cam.T_cam_ins)
        D = None if cam.rectified else cam.D
        if ground is None:
            plane_z = conventions.ground_z(T_cam_world, T_ins_ned, self.frames[camera].radalt[i])
            return conventions.backproject_to_plane(cam.K, T_cam_world, pixels, plane_z, D=D)
        rays = conventions.pixels_to_rays(cam.K, pixels, D) @ T_cam_world[:3, :3].T
        origins = np.repeat(T_cam_world[None, :3, 3], len(rays), axis=0)
        t_hit = ground.raycast(origins, rays)["t_hit"]
        return origins + np.where(np.isfinite(t_hit), t_hit, np.nan)[:, None] * rays


# --------------------------------------------------------------------------
# Reading


def load_flight(path):
    """Load a convention-2 flight from its directory or its ``.db`` file."""
    path = Path(path)
    db = path if path.suffix == ".db" else path / DB_FILENAME
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        meta = _read_meta(con, db)
        cameras = _read_cameras(con, meta)
        frames = {name: _read_frames(con, name, db.parent) for name in cameras}
        clicks, tags = _read_clicks(con)
    finally:
        con.close()
    return Flight(db.parent, meta, cameras, frames, clicks, tags)


def _read_meta(con, db):
    if not _table_exists(con, _META):
        raise LegacyDatabaseError(
            f"{db} has no {_META} table: it is a v1 database. "
            "Convert it with scripts/migrate_v1_db.py."
        )
    meta = dict(con.execute(f"SELECT key, value FROM {_META}"))
    if meta.get("convention") != CONVENTION:
        raise LegacyDatabaseError(
            f"{db} is convention {meta.get('convention')!r}, expected {CONVENTION!r}."
        )
    return meta


def _read_cameras(con, meta):
    cameras = {}
    rows = con.execute(
        f"SELECT sensorID, resolution, intrinsics1, intrinsics2, extrinsics "
        f"FROM {_PARAMETERS}"
    )
    for name, resolution, intrinsics1, intrinsics2, extrinsics in rows:
        width, height = json.loads(resolution)
        fx, fy, cx, cy = json.loads(intrinsics1)
        cameras[name] = CameraModel(
            name=name,
            K=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
            D=np.array(json.loads(intrinsics2), dtype=np.float64),
            T_cam_ins=np.array(json.loads(extrinsics), dtype=np.float64).reshape(4, 4),
            width=int(width),
            height=int(height),
            rectified=meta[f"rectified:{name}"] == "1",
        )
    return cameras


def _read_frames(con, camera, directory):
    rows = con.execute(
        f"SELECT x, y, z, q, u, a, t, rtk_status, ins_status, radalt, save_loc, "
        f"cam_time1, cam_time2, ins_time1, ins_time2 "
        f"FROM {images_table(camera)} ORDER BY rowid"
    ).fetchall()
    if not rows:
        empty = np.zeros((0,))
        return CameraFrames(
            np.zeros((0, 3)), np.zeros((0, 4)), empty, empty, empty, [], np.zeros((0, 4))
        )
    cols = list(zip(*rows))
    return CameraFrames(
        enh=np.array(cols[0:3], dtype=np.float64).T,
        quat_xyzw=np.array(cols[3:7], dtype=np.float64).T,
        rtk_status=np.array(cols[7]),
        ins_status=np.array(cols[8]),
        radalt=np.array(cols[9], dtype=np.float64),
        image_path=[str(directory / Path(s).name) for s in cols[10]],
        times=np.array(cols[11:15], dtype=np.float64).T,
    )


def _read_clicks(con):
    rows = con.execute(f"SELECT x, y, z, tag FROM {_CLICKS} ORDER BY rowid").fetchall()
    if not rows:
        return np.zeros((0, 3)), np.zeros((0,), dtype=int)
    data = np.array(rows, dtype=np.float64)
    return data[:, :3], data[:, 3].astype(int)


def _table_exists(con, table):
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def frame_index(path, camera, image_name):
    """Frame index of the image file ``image_name`` in ``camera``'s images
    table of the database at ``path`` (directory or .db), or None if the
    database, the table or the image is not there (yet). Works on any
    convention; used by writers running beside ``flight_db_node``."""
    path = Path(path)
    db = path if path.suffix == ".db" else path / DB_FILENAME
    if not db.exists():
        return None
    table = images_table(camera)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        if not _table_exists(con, table):
            return None
        suffix = "/" + image_name
        row = con.execute(
            f"SELECT rowid FROM {table} WHERE save_loc = ? OR substr(save_loc, -?) = ?",
            (image_name, len(suffix), suffix),
        ).fetchone()
        if row is None:
            return None
        return con.execute(f"SELECT COUNT(*) FROM {table} WHERE rowid < ?", (row[0],)).fetchone()[0]
    finally:
        con.close()


# --------------------------------------------------------------------------
# Writing (used by flight_db_node and scripts/migrate_v1_db.py)


def source_version():
    """``git describe`` of this source tree, or "unknown" for an installed copy.
    Writers record it in the ``writer`` meta value."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "describe", "--always", "--dirty"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def open_for_writing(path, utm_zone, utm_letter, source, writer):
    """Create, or reopen, a convention-2 database and return the connection.

    Reopening an existing file is allowed (a restarted node keeps appending),
    but its stored meta values must match the arguments.
    """
    con = sqlite3.connect(str(path))
    con.execute(f"CREATE TABLE IF NOT EXISTS {_META} (key TEXT UNIQUE, value TEXT)")
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {_PARAMETERS} (sensorID TEXT UNIQUE, "
        "resolution array, intrinsics1 array, intrinsics2 array, extrinsics array)"
    )
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {_CLICKS} (x REAL, y REAL, zone_num INTEGER, "
        "zone_letter TEXT, z REAL, z_msl REAL, tag INTEGER)"
    )
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {_INS_DATA} (x REAL, y REAL, z REAL, q REAL, "
        "u REAL, a REAL, t REAL, insStatus INTEGER, hdwStatus INTEGER, "
        "time1 REAL UNIQUE, time2 REAL)"
    )
    wanted = {
        "convention": CONVENTION,
        "utm_zone": str(utm_zone),
        "utm_letter": str(utm_letter),
        "source": source,
        "writer": writer,
    }
    for key, value in wanted.items():
        con.execute(f"INSERT OR IGNORE INTO {_META} VALUES (?, ?)", (key, value))
    stored = dict(con.execute(f"SELECT key, value FROM {_META}"))
    for key in ("convention", "utm_zone", "utm_letter", "source"):
        if stored[key] != wanted[key]:
            raise ValueError(
                f"{path}: meta {key}={stored[key]!r}, but this writer has {wanted[key]!r}"
            )
    return con


def add_camera(con, camera):
    """Create the camera's images table and parameters row.

    If the camera is already stored with different parameters, raise
    ValueError instead of overwriting.
    """
    table = images_table(camera.name)
    K = camera.K
    if K[0, 1] != 0.0:
        raise ValueError("K has nonzero skew, which the parameters row cannot store")
    values = (
        camera.name,
        json.dumps([int(camera.width), int(camera.height)]),
        json.dumps([float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])]),
        json.dumps([float(d) for d in camera.D]),
        json.dumps([float(v) for v in np.asarray(camera.T_cam_ins).reshape(16)]),
    )
    con.execute(f"CREATE TABLE IF NOT EXISTS {table} ({_IMAGE_COLUMNS})")
    con.execute(f"INSERT OR IGNORE INTO {_PARAMETERS} VALUES (?, ?, ?, ?, ?)", values)
    stored = con.execute(
        f"SELECT sensorID, resolution, intrinsics1, intrinsics2, extrinsics "
        f"FROM {_PARAMETERS} WHERE sensorID = ?",
        (camera.name,),
    ).fetchone()
    if tuple(stored) != values:
        raise ValueError(f"camera {camera.name!r} is already stored with other parameters")
    rectified = "1" if camera.rectified else "0"
    key = f"rectified:{camera.name}"
    con.execute(f"INSERT OR IGNORE INTO {_META} VALUES (?, ?)", (key, rectified))
    if con.execute(f"SELECT value FROM {_META} WHERE key = ?", (key,)).fetchone()[0] != rectified:
        raise ValueError(f"camera {camera.name!r} is already stored with rectified != {rectified}")


def add_clicks(con, rows):
    """Insert survey clicks, but only into an empty clicks table.

    ``rows`` are (easting, northing, zone_num, zone_letter, z, z_msl, tag).
    Returns the number of rows inserted (0 if clicks were already present).
    """
    if con.execute(f"SELECT COUNT(*) FROM {_CLICKS}").fetchone()[0]:
        return 0
    con.executemany(f"INSERT INTO {_CLICKS} VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def add_frame(
    con,
    camera,
    *,
    east,
    north,
    height,
    quat_xyzw,
    rtk_status,
    ins_status,
    radalt,
    save_loc,
    cam_time1,
    cam_time2,
    ins_time1,
    ins_time2,
):
    """Append one frame to the camera's images table.

    Returns False if a frame with the same ``save_loc`` is already stored.
    """
    qx, qy, qz, qw = (float(v) for v in quat_xyzw)
    cur = con.execute(
        f"INSERT OR IGNORE INTO {images_table(camera)} "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            float(east), float(north), float(height), qx, qy, qz, qw,
            int(rtk_status), int(ins_status), float(radalt), str(save_loc),
            float(cam_time1), float(cam_time2), float(ins_time1), float(ins_time2),
        ),
    )
    return cur.rowcount == 1

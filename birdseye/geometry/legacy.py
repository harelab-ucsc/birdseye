"""Geometry of v1 flight databases, used only to migrate them to convention 2.

Ported from v1.0.0 (``git show v1.0.0:birdseye/<file>``):

- ``sub_node.py:413-416``: v1 stored the INS ``qn2b`` quaternion (x, y, z, w)
  as (y, x, -z, w) in the columns q, u, a, t.
- ``utilities.py:71-79`` ``poseRowToTransform``: the stored row read as a
  pose T_WI = [R(q, u, a, t) | (x, y, z)].
- ``birdseye.py:760-769`` ``ned_to_enu_se3`` and ``:195-224``: the camera
  extrinsics T_IC = boresight * (A * T_cam_imu * A^T), with a per-campaign
  roll/pitch boresight correction.
- ``birdseye.py:772-775`` ``frameProcessSetup``: T_WC = T_WI * T_IC, and
  ``:316-323`` ``correct_altitude``: radar range * cos(roll) * cos(pitch).
- ``birdseye.py:369-403`` ``_3Dto2D``: pixel = K * AXIS_SWAP * T_WC^-1 * P.

How this maps onto convention 2 (``birdseye.geometry.conventions``), with
A = ``T_NED_ENU``:

- The (y, x, -z, w) swap is conjugation by A, so v1's rotation is A R A with
  R = R(qn2b). Hence qn2b = (u, q, -a, t) (``qn2b_from_legacy``), and
  T_ins_world^-1 * T_WI = [A | 0] for every frame: v1's INS pose differs from
  convention 2's by the constant A.
- v1's camera frame is AXIS_SWAP times OpenCV's, a reflection (det -1).
  T_WC * AXIS_SWAP has the same projection as v1; negating its rotation makes
  it proper and flips only the sign of depth, so the pixels stay identical and
  points below the camera are in front of it.
- Together: T_cam_ins = [A | 0] * T_IC * AXIS_SWAP with the rotation negated
  (``cam_to_ins_from_legacy``), the same for every frame of a flight.
- v1's tilt-corrected radar range equals ``conventions.radar_altitude``.
"""

import datetime
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from birdseye.geometry import conventions

# v1 camera axes from OpenCV axes, birdseye.py:344 and :383.
AXIS_SWAP = np.array([[0.0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


@dataclass(frozen=True)
class Boresight:
    """One campaign of v1's boresight correction (birdseye.py:198-216)."""

    label: str
    first: datetime.date
    last: datetime.date  # inclusive; date.max for "and after"
    rr: float  # roll steps
    rp: float  # pitch steps
    ry: float = 0.0
    mod: float = 0.125  # degrees per step
    t: tuple = (0.0, 0.0, 0.0)


# The three blocks of v1.0.0 birdseye.py:198-208. Each campaign runs until the
# next one starts; 2025-05-03 .. 2025-05-20 and dates before 2025-03-18 have no
# block and are refused.
BORESIGHTS = (
    Boresight("2025/03/18", datetime.date(2025, 3, 18), datetime.date(2025, 4, 2), rr=-11, rp=2),
    Boresight("2025/04/03 to 2025/05/02", datetime.date(2025, 4, 3), datetime.date(2025, 5, 2), rr=4, rp=-5),
    Boresight("2025/05/21 and after", datetime.date(2025, 5, 21), datetime.date.max, rr=11, rp=-5),
)


def boresight_for(day):
    """The v1 boresight campaign covering ``day``; ValueError if none does."""
    for b in BORESIGHTS:
        if b.first <= day <= b.last:
            return b
    raise ValueError(f"no v1 boresight campaign covers {day.isoformat()}")


def qn2b_from_legacy(quat_legacy):
    """v1 (q, u, a, t) columns -> INS qn2b (x, y, z, w). Works on (4,) or (N,4)."""
    q = np.asarray(quat_legacy, dtype=np.float64)
    return np.stack([q[..., 1], q[..., 0], -q[..., 2], q[..., 3]], axis=-1)


def ned_to_enu_se3(pose_ned):
    """birdseye.py:760-769: A * T * A^T."""
    return conventions.T_NED_ENU @ pose_ned @ conventions.T_NED_ENU.T


def pose_row_to_transform(row):
    """utilities.py:71-79: (x, y, z, q, u, a, t) -> T_WI."""
    return conventions.homogeneous(Rotation.from_quat(np.asarray(row[3:7], dtype=np.float64)).as_matrix(), row[0:3])


def legacy_T_IC(extrinsics, boresight):
    """birdseye.py:195-224: the stored T_cam_imu -> v1's T_IC."""
    T_IC = ned_to_enu_se3(np.asarray(extrinsics, dtype=np.float64).reshape(4, 4))
    r_adj = Rotation.from_euler(
        "xyz", [boresight.rr * boresight.mod, boresight.rp * boresight.mod, boresight.ry * boresight.mod], degrees=True
    ).as_matrix()
    T_IC[:3, 3] = r_adj @ T_IC[:3, 3]
    T_IC[:3, 3] = np.asarray(boresight.t) + T_IC[:3, 3]
    T_IC[:3, :3] = r_adj @ T_IC[:3, :3]
    return T_IC


def legacy_T_WC(row, T_IC):
    """birdseye.py:772-775: v1's camera pose for one stored row."""
    return pose_row_to_transform(row) @ T_IC


def legacy_project(K, T_WC, points):
    """birdseye.py:369-403 ``_3Dto2D``: world points (N,3) -> pixels (N,2)."""
    P = np.column_stack([np.asarray(points, dtype=np.float64), np.ones(len(points))])
    cam = AXIS_SWAP @ np.linalg.inv(T_WC) @ P.T
    pixels = K @ cam[:3]
    return (pixels[:2] / pixels[2]).T


def legacy_radar_altitude(row, radalt):
    """birdseye.py:316-323 ``correct_altitude``."""
    roll, pitch, _ = Rotation.from_quat(np.asarray(row[3:7], dtype=np.float64)).as_euler("xyz")
    return abs(radalt * np.cos(roll) * np.cos(pitch))


def cam_to_ins_from_legacy(T_IC):
    """Convention-2 T_cam_ins equivalent to v1's T_IC (see the module notes)."""
    T = conventions.T_NED_ENU @ T_IC @ AXIS_SWAP
    T[:3, :3] *= -1.0
    return T


def cam_to_ins_from_row(row, T_IC):
    """T_cam_ins recovered from one stored row through both chains:
    T_ins_world(qn2b)^-1 * T_WC * AXIS_SWAP, rotation negated. Equal to
    ``cam_to_ins_from_legacy`` up to rounding if the quaternion mapping holds."""
    x, y, z = row[0:3]
    T_ins_world = conventions.ins_to_world(conventions.ins_to_ned(y, x, -z, qn2b_from_legacy(row[3:7])))
    T = np.linalg.inv(T_ins_world) @ legacy_T_WC(row, T_IC) @ AXIS_SWAP
    T[:3, :3] *= -1.0
    return T

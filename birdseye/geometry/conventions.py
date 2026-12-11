"""Geometry convention 2: the one definition of every frame and transform.

Notation
--------
``T_a_b`` is a 4x4 homogeneous transform that maps coordinates in frame ``a``
to coordinates in frame ``b`` (``p_b = T_a_b @ p_a``). Equivalently, it is the
pose of frame ``a`` expressed in frame ``b``. This is the naming already used in
``annotator_node.post_process``::

    T_cam_world = T_ned_enu @ T_ins_ned @ T_cam_ins

Frames
------
world  UTM ENU of the flight's zone: x = easting, y = northing,
       z = WGS84 ellipsoidal height, in metres.
ned    Same origin as ``world``, axes north, east, down.
ins    INS body frame: forward, right, down.
cam    OpenCV optical frame: x right, y down, z along the optical axis.

Sources
-------
* INS pose: ``stream_processor`` fills ``CaptureComplete.ins_pose_ned`` with
  position (N, E, -h) and orientation = the INS ``qn2b`` quaternion reordered
  to (x, y, z, w). ``ins_to_ned`` takes exactly those numbers.
* NED->ENU swap and the camera chain: ``annotator_node.post_process``.
* Radar ground plane: v1.0.0 ``birdseye.py`` ``frameProcessSetup`` (:772) puts
  ground points at ``z = T_WC[2, 3] - radalt``, after ``correct_altitude``
  (:316) has tilt-corrected the radar range. ``ground_z`` reproduces that.

UTM grid convergence (true north vs grid north, about 0.6 deg near Santa Cruz)
is not applied, matching v1. For near-level flight it acts like a constant
yaw offset of the camera, which the per-flight extrinsic calibration absorbs.

Only numpy and scipy are imported, so this module loads without ROS or Open3D.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# NED axes -> ENU axes: north becomes y, east becomes x, down becomes -z.
T_NED_ENU = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def homogeneous(R, t):
    """4x4 transform from a 3x3 rotation and a translation."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def ins_to_ned(north, east, down, quat_xyzw):
    """T_ins_ned: INS body -> NED, from the fields of ``ins_pose_ned``."""
    R = Rotation.from_quat(np.asarray(quat_xyzw, dtype=np.float64)).as_matrix()
    return homogeneous(R, [north, east, down])


def ins_to_world(T_ins_ned):
    """T_ins_world: INS body -> UTM ENU."""
    return T_NED_ENU @ T_ins_ned


def cam_to_world(T_ins_world, T_cam_ins):
    """T_cam_world: camera -> UTM ENU (the camera pose)."""
    return T_ins_world @ T_cam_ins


def world_to_cam_points(T_cam_world, points):
    """World points (N,3) -> camera-frame points (N,3)."""
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    R = T_cam_world[:3, :3]
    t = T_cam_world[:3, 3]
    return (points - t) @ R  # row form of R^T (p - t)


def _distortion_terms(xy, D):
    """Radial factor (N,) and tangential offsets (N,), (N,) of the plumb-bob model."""
    k1, k2, p1, p2 = D[:4]
    k3 = D[4] if len(D) > 4 else 0.0
    x = xy[:, 0]
    y = xy[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return radial, dx, dy


def distort(xy, D):
    """Apply plumb-bob distortion to normalized image coordinates (N,2).

    ``D`` is in OpenCV order ``[k1, k2, p1, p2]`` or ``[k1, k2, p1, p2, k3]``.
    """
    radial, dx, dy = _distortion_terms(xy, D)
    return np.column_stack((xy[:, 0] * radial + dx, xy[:, 1] * radial + dy))


def undistort(xy_distorted, D, iterations=100, tol=1e-12):
    """Inverse of ``distort`` on normalized image coordinates (N,2).

    The same fixed-point iteration as OpenCV's ``undistortPoints``:
    x <- (x_d - tangential(x)) / radial(x), repeated until ``distort(x)``
    reproduces the input to ``tol`` or ``iterations`` rounds have run.
    (v1 used ``cv2.undistortPointsIter`` with 100 rounds and a 0.003 px stop.)
    """
    xy_d = np.asarray(xy_distorted, dtype=np.float64).reshape(-1, 2)
    xy = xy_d.copy()
    for _ in range(iterations):
        radial, dx, dy = _distortion_terms(xy, D)
        xy = np.column_stack(((xy_d[:, 0] - dx) / radial, (xy_d[:, 1] - dy) / radial))
        if np.max(np.abs(distort(xy, D) - xy_d), initial=0.0) < tol:
            break
    return xy


def undistort_pixels(K, D, pixels):
    """Distorted pixels (N,2) -> pixels of the rectified image with the same K."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    xy = undistort((pixels - K[:2, 2]) / np.diag(K)[:2], D)
    return xy * np.diag(K)[:2] + K[:2, 2]


def cam_to_pixels(K, points_cam, D=None):
    """Camera-frame points (N,3) -> pixels (N,2) and an in-front mask (N,).

    Pass ``D`` only for images that are not rectified. Points behind the camera
    still get pixel values; use the mask to discard them.
    """
    in_front = points_cam[:, 2] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = points_cam[:, :2] / points_cam[:, 2:3]
    if D is not None:
        xy = distort(xy, D)
    return xy @ K[:2, :2].T + K[:2, 2], in_front


def project(K, T_cam_world, points, D=None):
    """World points (N,3) -> pixels (N,2) and an in-front-of-camera mask (N,)."""
    return cam_to_pixels(K, world_to_cam_points(T_cam_world, points), D)


def radar_altitude(T_ins_ned, radalt):
    """Tilt-corrected radar altitude (m above the flat ground).

    The radar points along the INS body z axis, so its slant range is
    corrected by the cosine between body z and down, which is
    ``T_ins_ned[2, 2]``. (v1 ``correct_altitude`` used cos(roll)*cos(pitch);
    the two are identical.)
    """
    return abs(radalt * T_ins_ned[2, 2])


def ground_z(T_cam_world, T_ins_ned, radalt):
    """Height of the flat ground plane under the camera, from the radar."""
    return T_cam_world[2, 3] - radar_altitude(T_ins_ned, radalt)


def pixels_to_rays(K, pixels, D=None):
    """Pixels (N,2) -> camera-frame rays (N,3) with z = 1.

    Pass ``D`` only for images that are not rectified; their pixels are
    undistorted first. Inverse of ``cam_to_pixels`` up to the ray's length.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    xy = (pixels - K[:2, 2]) / np.diag(K)[:2]
    if D is not None:
        xy = undistort(xy, D)
    return np.column_stack((xy, np.ones(len(xy))))


def backproject_to_plane(K, T_cam_world, pixels, plane_z, D=None):
    """Pixels (N,2) -> world points (N,3) on the plane z = plane_z.

    Pass ``D`` only for images that are not rectified. Rows whose ray does not
    reach the plane in front of the camera are NaN.
    """
    rays_world = pixels_to_rays(K, pixels, D) @ T_cam_world[:3, :3].T
    center = T_cam_world[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (plane_z - center[2]) / rays_world[:, 2]
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)  # level rays give inf
    return center + s[:, None] * rays_world

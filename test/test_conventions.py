import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from birdseye.camera.camera import PinholeCameraModel
from birdseye.geometry import conventions as cv

K = np.array([[900.0, 0.0, 640.0], [0.0, 905.0, 400.0], [0.0, 0.0, 1.0]])

# Down-looking camera, image top toward the INS front:
# camera x (right) = body y (right), camera y (down in image) = -body x,
# camera z (optical axis) = body z (down).
R_CAM_INS = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_CAM_INS = cv.homogeneous(R_CAM_INS, [0.02, -0.09, 0.03])

E, N, H = 584113.7441, 4093381.8420, 112.5


def oblique_pose():
    """Camera pose at UTM scale with yaw, pitch and roll all nonzero."""
    q = Rotation.from_euler("ZYX", [37.0, 6.0, -4.0], degrees=True).as_quat()
    T_ins_ned = cv.ins_to_ned(N, E, -H, q)
    return T_ins_ned, cv.cam_to_world(cv.ins_to_world(T_ins_ned), T_CAM_INS)


def test_heading_east_points_body_forward_east():
    q = Rotation.from_euler("z", 90.0, degrees=True).as_quat()  # yaw 90 deg = east
    T_ins_world = cv.ins_to_world(cv.ins_to_ned(10.0, 20.0, -5.0, q))
    assert np.allclose(T_ins_world[:3, 0], [1.0, 0.0, 0.0])  # body forward -> east
    assert np.allclose(T_ins_world[:3, 3], [20.0, 10.0, 5.0])  # (E, N, height)


def test_level_down_looking_camera_sees_straight_down():
    T_ins_ned = cv.ins_to_ned(N, E, -H, [0.0, 0.0, 0.0, 1.0])
    T_cam_world = cv.cam_to_world(cv.ins_to_world(T_ins_ned), T_CAM_INS)
    assert np.allclose(T_cam_world[:3, 2], [0.0, 0.0, -1.0])  # optical axis
    ground = cv.backproject_to_plane(K, T_cam_world, [[K[0, 2], K[1, 2]]], 100.0)
    assert np.allclose(ground[0, :2], T_cam_world[:2, 3])  # principal point is nadir
    assert np.isclose(ground[0, 2], 100.0)


def test_project_matches_pinhole_camera_model():
    _, T_cam_world = oblique_pose()
    pts = cv.backproject_to_plane(K, T_cam_world, [[10.0, 20.0], [640.0, 400.0], [1200.0, 780.0]], 100.0)
    cam = PinholeCameraModel(K, np.zeros(5), T_CAM_INS, (1280, 800), "test", rectified=True)
    expected, expected_front = cam.world_to_image(pts, np.linalg.inv(T_cam_world))
    pixels, in_front = cv.project(K, T_cam_world, pts)
    assert np.allclose(pixels, expected, atol=1e-9)
    assert np.array_equal(in_front, expected_front)


def test_distortion_matches_opencv():
    _, T_cam_world = oblique_pose()
    D = np.array([0.045, -0.062, -0.00065, -0.00059, 0.01])
    pts = cv.backproject_to_plane(K, T_cam_world, [[30.0, 50.0], [700.0, 300.0], [1250.0, 790.0]], 100.0)
    # Hand OpenCV camera-frame points so both sides start from identical numbers.
    pc = cv.world_to_cam_points(T_cam_world, pts)
    expected, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)
    pixels, _ = cv.project(K, T_cam_world, pts, D)
    assert np.allclose(pixels, expected.reshape(-1, 2), atol=1e-8)
    assert not np.allclose(pixels, cv.project(K, T_cam_world, pts)[0])  # D mattered


def test_backproject_round_trip_at_utm_scale():
    _, T_cam_world = oblique_pose()
    pixels = np.array([[0.0, 0.0], [640.25, 400.75], [1279.0, 799.0], [12.5, 700.0]])
    ground = cv.backproject_to_plane(K, T_cam_world, pixels, 100.0)
    assert np.allclose(ground[:, 2], 100.0)
    reprojected, in_front = cv.project(K, T_cam_world, ground)
    assert in_front.all()
    assert np.allclose(reprojected, pixels, atol=1e-6)


def test_undistort_inverts_distort_like_opencv():
    D = np.array([-0.28, 0.08, 0.0007, -0.0004, 0.01])
    pixels = np.array([[0.0, 0.0], [1279.0, 799.0], [640.0, 400.0], [100.0, 700.0], [1200.5, 33.25]])
    ours = cv.undistort_pixels(K, D, pixels)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-10)
    if hasattr(cv2, "undistortPointsIter"):
        ref = cv2.undistortPointsIter(pixels, K, D, None, K, criteria)
    else:
        ref = cv2.undistortPoints(pixels, K, D, R=None, P=K, criteria=criteria)
    assert np.allclose(ours, np.squeeze(ref), atol=1e-6)
    xy = (ours - K[:2, 2]) / np.diag(K)[:2]
    redistorted = cv.distort(xy, D) * np.diag(K)[:2] + K[:2, 2]
    assert np.allclose(redistorted, pixels, atol=1e-8)


def test_backproject_with_distortion_inverts_project_with_distortion():
    D = np.array([-0.28, 0.08, 0.0007, -0.0004, 0.0])
    _, T_cam_world = oblique_pose()
    rng = np.random.default_rng(1)
    ground = np.column_stack((E + rng.uniform(-8, 8, 50), N + rng.uniform(-8, 8, 50), np.full(50, 100.0)))
    pixels, in_front = cv.project(K, T_cam_world, ground, D=D)
    assert in_front.all()
    back = cv.backproject_to_plane(K, T_cam_world, pixels, 100.0, D=D)
    assert np.max(np.abs(back - ground)) < 1e-6


def test_backproject_rejects_rays_that_miss_the_plane():
    _, T_cam_world = oblique_pose()
    above = cv.backproject_to_plane(K, T_cam_world, [[640.0, 400.0]], H + 50.0)
    assert np.isnan(above).all()  # plane behind the camera
    level = np.array([[1, 0, 0, E], [0, 0, -1, N], [0, 1, 0, H], [0, 0, 0, 1.0]])
    hit = cv.backproject_to_plane(K, level, [[640.0, 400.0]], 100.0)
    assert np.isnan(hit).all()  # optical axis horizontal


@pytest.mark.parametrize("roll_deg", [0.0, 12.0, 30.0])
def test_ground_z_tilt_corrects_the_radar_range(roll_deg):
    q = Rotation.from_euler("x", roll_deg, degrees=True).as_quat()
    T_ins_ned = cv.ins_to_ned(N, E, -H, q)
    T_cam_world = cv.cam_to_world(cv.ins_to_world(T_ins_ned), T_CAM_INS)
    expected = T_cam_world[2, 3] - 10.0 * np.cos(np.radians(roll_deg))
    assert np.isclose(cv.ground_z(T_cam_world, T_ins_ned, 10.0), expected)

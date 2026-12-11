import numpy as np
from fixtures.simple_camera import make_camera, make_oblique_utm_camera
from birdseye.camera.camera import PinholeCameraModel
from birdseye.geometry import conventions

D_WIDE = np.array([-0.28, 0.08, 0.0007, -0.0004, 0.0])


def wide_camera(rectified):
    cam, T_cam_world = make_oblique_utm_camera()
    return PinholeCameraModel(cam.K, D_WIDE, cam.T_cam_ins, (640, 480), "wide", rectified), T_cam_world


def test_unrectified_camera_round_trips_distorted_pixels():
    cam, T_cam_world = wide_camera(rectified=False)
    pixels = np.array([[5.0, 7.0], [320.0, 240.0], [630.0, 470.0], [12.5, 400.25]])
    origins, dirs = cam.image_to_rays(pixels, T_cam_world)
    points = origins + 12.0 * dirs
    back, in_front = cam.world_to_image(points, np.linalg.inv(T_cam_world))
    assert in_front.all()
    assert np.allclose(back, pixels, rtol=0, atol=1e-6)
    # the corners are far from where a pinhole would put them
    pinhole, _ = conventions.project(cam.K, T_cam_world, points)
    assert np.abs(pinhole - pixels).max() > 20.0


def test_rectified_camera_ignores_distortion():
    cam, T_cam_world = wide_camera(rectified=True)
    pixels = np.array([[5.0, 7.0], [630.0, 470.0]])
    origins, dirs = cam.image_to_rays(pixels, T_cam_world)
    points = origins + 12.0 * dirs
    expected, _ = conventions.project(cam.K, T_cam_world, points)
    assert np.allclose(expected, pixels, rtol=0, atol=1e-6)
    assert np.allclose(cam.world_to_image(points, np.linalg.inv(T_cam_world))[0], pixels, rtol=0, atol=1e-6)


def test_principal_ray_identity_pose():
    cam, T_cam_world = make_camera()
    pixels = np.array([[320, 240]])
    origins, dirs = cam.image_to_rays(pixels, T_cam_world)
    assert origins.shape == (1, 3)
    assert np.allclose(
        dirs[0],
        np.array([0.0, 0.0, -1.0]),
        atol=1e-6,
    )


def test_ray_determinism():
    cam, T_cam_world = make_camera()
    pixels = np.array([[320, 240]])  # principal point
    origins1, dirs1 = cam.image_to_rays(pixels, T_cam_world)
    origins2, dirs2 = cam.image_to_rays(pixels, T_cam_world)
    assert np.allclose(dirs1[0], dirs2[0])
    assert np.allclose(origins1[0], origins2[0])


def test_ray_normalization():
    cam, T_cam_world = make_camera()
    pixels = np.array([[100, 200], [400, 300]])
    _, dirs = cam.image_to_rays(pixels, T_cam_world)
    for d in dirs:
        assert np.isclose(np.linalg.norm(d), 1.0, atol=1e-6)


def test_world_to_image_consistency():
    cam, T_cam_world = make_camera()
    pts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
        ]
    )
    pixels, in_front = cam.world_to_image(pts, np.linalg.inv(T_cam_world))
    assert np.all(in_front)

    origins, dirs = cam.image_to_rays(pixels, T_cam_world)
    vecs = pts - origins
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    assert np.allclose(vecs, dirs, atol=1e-5)

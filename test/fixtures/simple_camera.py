import numpy as np
from scipy.spatial.transform import Rotation as R
from birdseye.camera.camera import PinholeCameraModel


def make_camera():
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float64)
    D = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    T_cam_ins = np.eye(4)

    # camera at z=10 looking straight down: 180 deg about x (a proper rotation)
    T_WC = np.eye(4)
    T_WC[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_WC[:3, 3] = np.array([0, 0, 10])

    return PinholeCameraModel(K, D, T_cam_ins, (640, 480), "test", rectified=True), T_WC


def make_oblique_utm_camera(ground_z=100.0):
    """Yawed, tilted camera at UTM-sized coordinates, 12.5 m above ground_z.

    Neither its rotation nor its translation is symmetric, so it tells a
    camera->world transform apart from a world->camera one, and its
    coordinates are large enough that float32 would round them.
    """
    cam, _ = make_camera()
    T_WC = np.eye(4)
    T_WC[:3, :3] = (
        R.from_euler("z", 37.0, degrees=True)
        * R.from_euler("x", 190.0, degrees=True)
    ).as_matrix()
    T_WC[:3, 3] = np.array([584113.7441, 4093381.8420, ground_z + 12.5])
    return cam, T_WC

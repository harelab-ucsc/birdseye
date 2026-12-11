import yaml
import cv2

import numpy as np

from dataclasses import dataclass
from matplotlib.path import Path

from birdseye.geometry import conventions


@dataclass
class Ray:
    origin: np.ndarray  # (3,)
    direction: np.ndarray  # (3,)


@dataclass
class CameraConfig:
    name: str
    K: np.ndarray
    D: np.ndarray
    width: int
    height: int
    T_cam_ins: np.ndarray

    def image_shape(self):
        return (self.width, self.height)


class SensorConfigLoader:
    def __init__(self, yaml_path):
        with open(yaml_path, "r") as f:
            self.raw = yaml.safe_load(f)

    def get_camera(self, name: str) -> CameraConfig:
        cam = self.raw["cameras"][name]

        intr = cam["intrinsics"]
        dist = cam["distortion"]
        res = cam["resolution"]

        K = np.array(
            [
                [intr["fx"], 0.0, intr["cx"]],
                [0.0, intr["fy"], intr["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        D = np.array([dist["k1"], dist["k2"], dist["p1"], dist["p2"], dist["k3"]])
        T_cam_ins = np.array(cam["T_cam_ins"], dtype=np.float64)

        return CameraConfig(
            name=name,
            K=K,
            D=D,
            width=res["width"],
            height=res["height"],
            T_cam_ins=T_cam_ins,
        )

    def list_cameras(self):
        return list(self.raw["cameras"].keys())


class PinholeCameraModel:
    """Pinhole camera with plumb-bob distortion ``D``.

    ``rectified`` says which pixels the model works in: True for images that
    were undistorted before saving (stream_processor remaps rgb_1..rgb_4), so
    ``D`` is ignored; False for distorted images, whose pixels are undistorted
    before back-projection and distorted after projection. Same math as
    ``flightdb.Flight`` (``birdseye.geometry.conventions``).
    """

    def __init__(self, K, D, T_cam_ins, res, name, rectified):
        self.K = K
        self.D = D
        self.T_cam_ins = T_cam_ins
        width, height = res
        self.width = width
        self.height = height
        self.name = name
        self.rectified = rectified

    @property
    def distortion(self):
        """``D`` for distorted images, None for rectified ones."""
        return None if self.rectified else self.D

    @classmethod
    def from_config(cls, cam_cfg, rectified):
        """
        Build camera from CameraConfig, flightdb.CameraModel or a dict-like
        YAML object. The calibration does not say whether the saved images are
        rectified, so the caller does.
        """

        # Support both dataclass + raw dict usage
        if hasattr(cam_cfg, "K"):
            K = cam_cfg.K
            D = cam_cfg.D
            T_cam_ins = cam_cfg.T_cam_ins
            width = cam_cfg.width
            height = cam_cfg.height
            name = cam_cfg.name
        else:
            intr = cam_cfg["intrinsics"]
            dist = cam_cfg["distortion"]
            res = cam_cfg["resolution"]

            K = np.array(
                [
                    [intr["fx"], 0.0, intr["cx"]],
                    [0.0, intr["fy"], intr["cy"]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            D = np.array([dist["k1"], dist["k2"], dist["p1"], dist["p2"], dist["k3"]])
            T_cam_ins = np.asarray(cam_cfg["T_cam_ins"], dtype=np.float64)
            width = res["width"]
            height = res["height"]
            name = cam_cfg.get("frame", "unknown")

        return cls(K=K, D=D, T_cam_ins=T_cam_ins, res=(width, height), name=name, rectified=rectified)

    def image_shape(self):
        return (self.width, self.height)

    def pixel_rays(self, pixels):
        """
        Convert image pixels to unit rays in the camera frame
        (``conventions.pixels_to_rays``, undistorting unless rectified).

        Parameters
        ----------
        pixels : (N,2)

        Returns
        -------
        dirs_cam : (N,3)
        """
        dirs_cam = conventions.pixels_to_rays(self.K, pixels, self.distortion)
        return dirs_cam / np.linalg.norm(dirs_cam, axis=1, keepdims=True)

    def image_to_rays(self, pixels, T_cam_world):
        """
        Back-project pixels to world rays.

        T_cam_world maps camera coordinates to world coordinates (the camera
        pose). Computed in float64: world coordinates are UTM-sized, and
        float32 rounds a northing of ~4e6 m to 0.25 m steps.

        returns:
            origins: (N,3)
            directions: (N,3) unit vectors
        """
        dirs_cam = self.pixel_rays(pixels)

        R = T_cam_world[:3, :3]
        t = T_cam_world[:3, 3]
        origins = np.repeat(np.asarray(t, dtype=np.float64)[None, :], dirs_cam.shape[0], axis=0)
        dirs_world = (R @ dirs_cam.T).T
        dirs_world /= np.linalg.norm(dirs_world, axis=1, keepdims=True) + 1e-12
        return origins, dirs_world

    # Forward projection (3D -> 2D)
    def world_to_image(self, world_points, T_world_cam):
        """T_world_cam maps world coordinates to camera coordinates, i.e. the
        inverse of the camera pose T_cam_world used by image_to_rays.
        Pixels as ``conventions.cam_to_pixels``, distorted unless rectified."""
        world_points = np.asarray(world_points, dtype=np.float64)
        if world_points.shape[0] == 0:
            return np.zeros((0, 2)), np.zeros((0,), dtype=bool)
        cam = world_points[:, :3] @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
        return conventions.cam_to_pixels(self.K, cam, self.distortion)

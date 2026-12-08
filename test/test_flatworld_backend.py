import numpy as np
from fixtures.simple_camera import make_camera
from birdseye.camera.projection_models import FlatWorldBackend, ProjectionEngine


def test_flat_world_intersection():
    backend = FlatWorldBackend(ground_z=0.0)
    origins = np.array([[0, 0, 10.0]])
    dirs = np.array([[0, 0, -1.0]])
    t_hit = backend.raycast(origins, dirs)["t_hit"]
    assert t_hit.shape == (1,)
    assert np.isclose(t_hit[0], 10.0)


def test_flat_world_misses_are_inf():
    backend = FlatWorldBackend(ground_z=0.0)
    origins = np.array([[0, 0, 10.0], [0, 0, 10.0]])
    dirs = np.array([[1.0, 0, 0], [0, 0, 1.0]])  # parallel; pointing away
    t_hit = backend.raycast(origins, dirs)["t_hit"]
    assert np.isinf(t_hit).all()


def test_image_to_world_round_trip():
    cam, T_cam_world = make_camera()
    engine = ProjectionEngine(cam, FlatWorldBackend(ground_z=0.0))
    pixels = np.array([[320, 240], [300, 240], [340, 260]], dtype=float)
    hit = engine.image_to_world(pixels, T_cam_world)
    assert hit.valid.all()
    assert np.allclose(hit.points[:, 2], 0.0)
    reproject, in_front = engine.world_to_image(hit.points, np.linalg.inv(T_cam_world))
    assert in_front.all()
    assert np.allclose(reproject, pixels, atol=1e-9)

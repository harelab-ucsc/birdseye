"""The ground model of Flight, labels and the visibility tests: the default
radar plane, a flat backend and a mesh backend; and the camera model shared
with annotator_node."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from birdseye import flightdb
from birdseye.camera.camera import PinholeCameraModel
from birdseye.camera.projection_models import FlatWorldBackend, MeshBackend
from birdseye.evaluation import geospatial
from birdseye.labels import check_labels, labels_from_flight, read_labels, target_clicks
from conftest import E, GROUND, N, write_flight_db

CAMERAS = ["rgb_1", "wide_1"]  # rectified; distorted
MESH_TOLERANCE_M = 1e-3  # scripts/labels_from_db.py MESH_SELF_CHECK_M


def box(x0, y0, z0, sx, sy, sz):
    mesh = o3d.geometry.TriangleMesh.create_box(width=sx, height=sy, depth=sz)
    mesh.translate([x0, y0, z0])
    return mesh


def ground_mesh(*extra):
    """200 m square, top face at GROUND, plus ``extra`` meshes."""
    mesh = box(E - 100.0, N - 100.0, GROUND - 0.01, 200.0, 200.0, 0.01)
    for m in extra:
        mesh += m
    return mesh


def lifted(flight):
    """Clicks 0.5 m above the ground, as an RTK height error would put them.
    The radar plane ignores click heights; a backend snaps them down."""
    return replace(flight, clicks=flight.clicks + [0.0, 0.0, 0.5])


@pytest.mark.parametrize("camera", CAMERAS)
def test_pinhole_camera_model_matches_flight(down_flight, camera):
    model = down_flight.cameras[camera]
    cam = PinholeCameraModel.from_config(model, model.rectified)
    T_cam_world = down_flight.cam_to_world(camera, 2)

    expected, expected_front = down_flight.project(camera, 2, down_flight.clicks)
    pixels, in_front = cam.world_to_image(down_flight.clicks, np.linalg.inv(T_cam_world))
    assert np.array_equal(in_front, expected_front)
    assert np.allclose(pixels, expected, rtol=0, atol=1e-6)

    origins, dirs = cam.image_to_rays(expected, T_cam_world)
    ground = origins + dirs * ((GROUND - origins[:, 2]) / dirs[:, 2])[:, None]
    assert np.allclose(ground, down_flight.backproject(camera, 2, expected), rtol=0, atol=1e-6)


@pytest.mark.parametrize("camera", CAMERAS)
def test_flat_backend_at_the_radar_plane_matches_the_default(down_flight, camera):
    pixels = np.array([[0.0, 0.0], [641.2, 401.9], [1279.0, 799.0], [100.5, 650.25]])
    for i in range(len(down_flight.frames[camera])):
        plane = FlatWorldBackend(ground_z=down_flight.ground_z(camera, i))
        default = down_flight.backproject(camera, i, pixels)
        assert np.allclose(down_flight.backproject(camera, i, pixels, plane), default, rtol=0, atol=1e-9)


@pytest.mark.parametrize("camera", CAMERAS)
def test_labels_on_flat_ground_backends_match_the_radar_plane(down_flight, camera):
    flight = lifted(down_flight)
    frames = range(len(flight.frames[camera]))
    idx = target_clicks(flight)
    default = labels_from_flight(flight, camera, frames, idx)
    assert len(default) > 10

    flat = labels_from_flight(flight, camera, frames, idx, ground=FlatWorldBackend(ground_z=GROUND))
    assert np.array_equal(flat.frame_idx, default.frame_idx)
    assert np.allclose(flat.xy, default.xy, rtol=0, atol=1e-9)

    mesh = MeshBackend.from_triangle_mesh(ground_mesh())
    on_mesh = labels_from_flight(flight, camera, frames, idx, ground=mesh)
    assert np.array_equal(on_mesh.frame_idx, default.frame_idx)
    assert np.allclose(on_mesh.xy, default.xy, rtol=0, atol=1e-2)
    assert check_labels(flight, camera, on_mesh, mesh) < MESH_TOLERANCE_M


@pytest.mark.parametrize("camera", CAMERAS)
def test_mesh_hides_a_click_under_a_roof(down_flight, camera):
    flight = lifted(down_flight)
    frames = range(len(flight.frames[camera]))
    idx = target_clicks(flight)
    k = np.flatnonzero((flight.clicks[:, 0] == E) & (flight.clicks[:, 1] == N))[0]
    roof = box(E - 2.0, N - 2.0, GROUND + 4.0, 4.0, 4.0, 0.2)  # over click k, below the cameras

    open_sky = MeshBackend.from_triangle_mesh(ground_mesh())
    roofed = MeshBackend.from_triangle_mesh(ground_mesh(roof))
    seen = geospatial.clicks_in_view(flight, camera, frames, idx, geospatial.V1_BUFFER_PX, ground=open_sky)
    seen_roofed = geospatial.clicks_in_view(flight, camera, frames, idx, geospatial.V1_BUFFER_PX, ground=roofed)
    assert seen[k] and not seen_roofed[k]
    assert seen_roofed.sum() > 10  # the other clicks are still seen

    # the roof does not change where the hidden click is placed
    assert np.allclose(geospatial.clicks_on_ground(flight, camera, 0, [k], roofed)[0], [E, N, GROUND], atol=1e-4)

    labels = labels_from_flight(flight, camera, frames, idx, ground=roofed)
    assert check_labels(flight, camera, labels, roofed) < MESH_TOLERANCE_M


def test_labels_from_db_script_with_mesh(tmp_path, down_flight):
    flight = lifted(down_flight)
    write_flight_db(flight, tmp_path)
    mesh_path = tmp_path / "ground.ply"
    assert o3d.io.write_triangle_mesh(str(mesh_path), ground_mesh())
    path = Path(__file__).resolve().parents[1] / "scripts" / "labels_from_db.py"
    spec = importlib.util.spec_from_file_location("labels_from_db", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    assert script.main([str(tmp_path), "--camera", "wide_1", "--mesh", str(mesh_path)]) == 0
    written = read_labels(tmp_path / "labels_wide_1.txt")
    stored = flightdb.load_flight(tmp_path)
    expected = labels_from_flight(stored, "wide_1", range(4), target_clicks(stored))
    assert np.array_equal(written.frame_idx, expected.frame_idx)
    assert np.allclose(written.xy, expected.xy, rtol=0, atol=1e-2)

    with pytest.raises(ValueError, match="no triangles"):
        script.main([str(tmp_path), "--mesh", str(tmp_path / "missing.ply")])

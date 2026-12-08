import numpy as np
import open3d as o3d
from fixtures.simple_camera import make_camera, make_oblique_utm_camera
from birdseye.camera.keyframes import TriangleCoverageKeyframeSelector
from birdseye.camera.projection_models import (
    FlatWorldBackend,
    MeshBackend,
    ProjectionEngine,
)

UTM_E, UTM_N, GROUND_Z = 584113.7441, 4093381.8420, 100.0


def utm_plane(size=200.0):
    """Legacy Open3D plane mesh centred on a UTM point, top face at GROUND_Z."""
    mesh = o3d.geometry.TriangleMesh.create_box(width=size, height=size, depth=0.01)
    mesh.translate([UTM_E - size / 2, UTM_N - size / 2, GROUND_Z - 0.01])
    return mesh


def test_visible_world_points_projects_with_the_camera_pose():
    cam, T_cam_world = make_oblique_utm_camera(GROUND_Z)
    engine = ProjectionEngine(cam, FlatWorldBackend(ground_z=GROUND_Z))
    pixels = np.array([[320.0, 240.0], [12.5, 400.25], [600.0, 33.0]])
    ground = engine.image_to_world(pixels, T_cam_world).points

    reproject, visible = engine.visible_world_points(
        ground, T_cam_world, occlusion_check=False
    )
    assert visible.all()
    assert np.allclose(reproject, pixels, atol=1e-6)


def test_mesh_backend_keeps_utm_precision():
    backend = MeshBackend.from_triangle_mesh(utm_plane())
    origin = np.array([[UTM_E + 0.0123, UTM_N - 0.0456, GROUND_Z + 10.0]])
    t_hit = backend.raycast(origin, np.array([[0.0, 0.0, -1.0]]))["t_hit"]
    assert np.isclose(t_hit[0], 10.0, atol=1e-4)

    snapped = backend.snap_points_along_direction(
        np.array([[UTM_E + 0.0123, UTM_N - 0.0456, GROUND_Z + 3.0]]),
        direction=[0, 0, 1],
    )
    assert np.allclose(snapped[0, :2], [UTM_E + 0.0123, UTM_N - 0.0456], atol=1e-6)
    assert np.isclose(snapped[0, 2], GROUND_Z, atol=1e-4)


def test_mesh_and_flat_world_agree_at_utm_scale():
    cam, T_cam_world = make_oblique_utm_camera(GROUND_Z)
    pixels = np.array([[320.0, 240.0], [100.0, 50.0], [630.0, 470.0]])
    flat = ProjectionEngine(cam, FlatWorldBackend(ground_z=GROUND_Z))
    mesh = ProjectionEngine(cam, MeshBackend.from_triangle_mesh(utm_plane()))
    p_flat = flat.image_to_world(pixels, T_cam_world).points
    p_mesh = mesh.image_to_world(pixels, T_cam_world).points
    assert np.allclose(p_flat, p_mesh, atol=1e-4)


def test_snap_keeps_rows_aligned():
    backend = MeshBackend.from_triangle_mesh(utm_plane(size=20.0))
    points = np.array(
        [
            [UTM_E, UTM_N, GROUND_Z + 1.0],
            [UTM_E + 500.0, UTM_N, GROUND_Z + 1.0],  # outside the mesh
            [UTM_E - 3.0, UTM_N + 2.0, GROUND_Z + 0.5],
        ]
    )
    snapped = backend.snap_points_along_direction(points, direction=[0, 0, 1])
    assert snapped.shape == points.shape
    assert np.isnan(snapped[1]).all()
    assert np.allclose(snapped[[0, 2], 2], GROUND_Z, atol=1e-4)


def test_numerical_jacobian_matches_analytic():
    cam, T_cam_world = make_oblique_utm_camera(GROUND_Z)
    engine = ProjectionEngine(cam, FlatWorldBackend(ground_z=GROUND_Z))
    Pw = engine.image_to_world(
        np.array([[320.0, 240.0], [50.0, 400.0]]), T_cam_world
    ).points
    # Express points near the camera so the finite difference is well conditioned.
    T_world_cam = np.linalg.inv(T_cam_world)
    J_a = engine.analytic_projection_jacobian(T_world_cam, Pw)
    J_n = engine.numerical_projection_jacobian(T_world_cam, Pw)
    assert np.allclose(J_n, J_a, rtol=1e-4, atol=1e-3)


def test_keyframe_selector_ignores_missed_rays():
    cam, T_cam_world = make_camera()
    plane = o3d.geometry.TriangleMesh.create_box(width=4, height=4, depth=0.01)
    plane.translate([-2, -2, -0.01])  # smaller than the footprint: edge rays miss
    engine = ProjectionEngine(cam, MeshBackend.from_triangle_mesh(plane))
    selector = TriangleCoverageKeyframeSelector(engine, plane, ray_stride=40)
    keep, stats = selector.should_keep(T_cam_world)
    assert keep
    assert stats["n_visible_triangles"] > 0

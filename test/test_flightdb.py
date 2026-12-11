import sqlite3

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from birdseye import flightdb
from birdseye.geometry import conventions as cv

E, N, H = 584113.7441, 4093381.8420, 112.5


def camera(name, rectified=True, fx=893.541):
    T = cv.homogeneous(
        Rotation.from_euler("z", 90.0, degrees=True).as_matrix(), [0.021811, -0.021906, 0.033318]
    )
    return flightdb.CameraModel(
        name=name,
        K=np.array([[fx, 0.0, 641.2], [0.0, 891.7, 401.9], [0.0, 0.0, 1.0]]),
        D=np.array([0.0452036, -0.0621829, -0.000650561, -0.000590446, 0.0]),
        T_cam_ins=T,
        width=1280,
        height=800,
        rectified=rectified,
    )


def frame(i, cam):
    q = Rotation.from_euler("ZYX", [10.0 * i, 2.0, -1.5], degrees=True).as_quat()
    return dict(
        east=E + i, north=N - 0.5 * i, height=H + 0.1 * i, quat_xyzw=q,
        rtk_status=3, ins_status=3, radalt=12.0 + i,
        save_loc=f"/data/flight/{cam}_1800000000.{i:09d}.png",
        cam_time1=1800000100.0 + i, cam_time2=1800000000.0 + i,
        ins_time1=1800000100.0 + i, ins_time2=1800000000.0 + i,
    )


def write_flight(db, cams=("rgb_1", "rgb_2"), n_frames=3):
    con = flightdb.open_for_writing(db, 10, "S", "capture_complete", "test")
    for name in cams:
        flightdb.add_camera(con, camera(name, rectified=(name != "multispec_1")))
    flightdb.add_clicks(con, [
        (E + 1.0, N + 2.0, 10, "S", 100.25, 132.8, 1),
        (E - 3.0, N + 0.5, 10, "S", 100.10, 132.7, 3),
    ])
    for name in cams:
        for i in range(n_frames):
            flightdb.add_frame(con, name, **frame(i, name))
    con.commit()
    con.close()


def test_round_trip_preserves_every_value(tmp_path):
    db = tmp_path / flightdb.DB_FILENAME
    write_flight(db, cams=("rgb_1", "multispec_1"))
    flight = flightdb.load_flight(tmp_path)

    assert flight.meta["convention"] == "2"
    assert flight.meta["utm_zone"] == "10" and flight.meta["utm_letter"] == "S"
    for name in ("rgb_1", "multispec_1"):
        stored, written = flight.cameras[name], camera(name, rectified=(name != "multispec_1"))
        assert np.array_equal(stored.K, written.K)
        assert np.array_equal(stored.D, written.D)
        assert np.array_equal(stored.T_cam_ins, written.T_cam_ins)
        assert (stored.width, stored.height) == (1280, 800)
        assert stored.rectified == written.rectified
        frames = flight.frames[name]
        assert len(frames) == 3
        for i in range(3):
            expected = frame(i, name)
            assert np.array_equal(frames.enh[i], [expected["east"], expected["north"], expected["height"]])
            assert np.array_equal(frames.quat_xyzw[i], expected["quat_xyzw"])
            assert frames.image_path[i] == str(tmp_path / expected["save_loc"].split("/")[-1])
            assert frames.radalt[i] == expected["radalt"]
    assert np.array_equal(flight.clicks, [[E + 1.0, N + 2.0, 100.25], [E - 3.0, N + 0.5, 100.10]])
    assert np.array_equal(flight.click_tags, [1, 3])


def test_flight_poses_follow_the_convention(tmp_path):
    write_flight(tmp_path / flightdb.DB_FILENAME)
    flight = flightdb.load_flight(tmp_path / flightdb.DB_FILENAME)
    f = frame(2, "rgb_2")
    T_ins_ned = cv.ins_to_ned(f["north"], f["east"], -f["height"], f["quat_xyzw"])
    T_cam_world = cv.cam_to_world(cv.ins_to_world(T_ins_ned), camera("rgb_2").T_cam_ins)
    assert np.array_equal(flight.cam_to_world("rgb_2", 2), T_cam_world)
    T_ins_world = cv.ins_to_world(flight.ins_to_ned("rgb_2", 2))
    assert np.allclose(T_ins_world[:3, 3], [f["east"], f["north"], f["height"]], atol=1e-9)
    assert flight.ground_z("rgb_2", 2) == cv.ground_z(T_cam_world, T_ins_ned, f["radalt"])


def test_v1_database_is_refused(tmp_path):
    db = tmp_path / flightdb.DB_FILENAME
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE cam0_images_flight_data (x REAL, y REAL, z REAL)")
    con.execute("CREATE TABLE parameters_flight_data (sensorID TEXT UNIQUE)")
    con.commit()
    con.close()
    with pytest.raises(flightdb.LegacyDatabaseError, match="migrate_v1_db"):
        flightdb.load_flight(tmp_path)


def test_reopening_appends_without_duplicating(tmp_path):
    db = tmp_path / flightdb.DB_FILENAME
    write_flight(db, cams=("rgb_1",), n_frames=2)

    con = flightdb.open_for_writing(db, 10, "S", "capture_complete", "restarted")
    flightdb.add_camera(con, camera("rgb_1"))  # same parameters: accepted
    assert flightdb.add_clicks(con, [(E, N, 10, "S", 100.0, 132.0, 2)]) == 0
    assert flightdb.add_frame(con, "rgb_1", **frame(1, "rgb_1")) is False
    assert flightdb.add_frame(con, "rgb_1", **frame(2, "rgb_1")) is True
    con.commit()
    con.close()

    flight = flightdb.load_flight(db)
    assert len(flight.frames["rgb_1"]) == 3
    assert len(flight.clicks) == 2


def test_conflicting_writes_raise(tmp_path):
    db = tmp_path / flightdb.DB_FILENAME
    write_flight(db, cams=("rgb_1",), n_frames=1)
    con = flightdb.open_for_writing(db, 10, "S", "capture_complete", "test")
    with pytest.raises(ValueError, match="other parameters"):
        flightdb.add_camera(con, camera("rgb_1", fx=900.0))
    with pytest.raises(ValueError, match="rectified"):
        flightdb.add_camera(con, camera("rgb_1", rectified=False))
    con.close()
    with pytest.raises(ValueError, match="utm_zone"):
        flightdb.open_for_writing(db, 11, "S", "capture_complete", "test")


def test_camera_names_must_be_plain_identifiers():
    with pytest.raises(ValueError):
        flightdb.images_table("rgb_1; DROP TABLE clicks_flight_data")


def test_frame_index_finds_images_by_file_name(tmp_path):
    write_flight(tmp_path / flightdb.DB_FILENAME, n_frames=4)
    assert flightdb.frame_index(tmp_path, "rgb_2", "rgb_2_1800000000.000000002.png") == 2
    assert flightdb.frame_index(tmp_path, "rgb_2", "000000002.png") is None  # a suffix, not a file name
    assert flightdb.frame_index(tmp_path, "rgb_9", "rgb_2_1800000000.000000002.png") is None
    assert flightdb.frame_index(tmp_path / "nowhere", "rgb_2", "x.png") is None

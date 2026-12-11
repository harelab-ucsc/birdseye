from types import SimpleNamespace as NS

import numpy as np
import pytest
import utm
from scipy.spatial.transform import Rotation

from birdseye import flightdb
from birdseye.flight_db_node import CaptureWriter, read_clicks_csv
from birdseye.geometry import conventions as cv

E, N, H = 584113.7441, 4093381.8420, 112.5


def capture(name, fx=893.541):
    q = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    return NS(
        camera_name=name,
        image_filename=f"{name}_1800000000.000000000.png",
        camera_model="pinhole",
        distortion_model="radtan",
        height=800,
        width=1280,
        fx=fx, fy=891.7, cx=641.2, cy=401.9,
        k1=0.0452, k2=-0.0622, k3=0.0, p1=-0.00065, p2=-0.00059,
        cam_pose_ins=NS(
            position=NS(x=0.021811, y=-0.021906, z=0.033318),
            orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3]),
        ),
    )


def message(i, names=("rgb_1", "multispec_1"), fx=893.541):
    q = Rotation.from_euler("ZYX", [5.0 * i, 1.0, -2.0], degrees=True).as_quat()
    cams = []
    for name in names:
        c = capture(name, fx=fx)
        c.image_filename = f"{name}_{1800000000 + i}.000000000.png"
        cams.append(c)
    return NS(
        header=NS(stamp=NS(sec=1800000000 + i, nanosec=250_000_000)),
        rtk_status=3,
        ins_status=3,
        utm_letter="S",
        utm_number="10",
        rad_altitude=NS(altitude=12.0 + i, snr=40),
        ins_pose_ned=NS(
            position=NS(x=N + i, y=E - i, z=-(H + 0.1 * i)),  # (N, E, -h)
            orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3]),
        ),
        cameras=cams,
    )


def clicks_csv(tmp_path, latlons, tag="1"):
    path = tmp_path / "clicks.csv"
    path.write_text(
        "".join(f"{lat},{lon},100.25,132.8,x,click{tag}\n" for lat, lon in latlons)
    )
    return path


def test_messages_round_trip_through_the_database(tmp_path):
    (tmp_path / "rgb_1_1799999999.000000000.png").write_text("earlier image")
    rows, zone = read_clicks_csv(clicks_csv(tmp_path, [(36.99, -122.06), (36.991, -122.061)]))
    writer = CaptureWriter(tmp_path, rows, zone, rectified_cameras=["rgb_1"])
    for i in range(3):
        written, skipped = writer.write(message(i), receipt_time=1800000100.0 + i)
        assert written == ["rgb_1", "multispec_1"] and skipped == []
    writer.close()

    flight = flightdb.load_flight(tmp_path)
    assert (flight.meta["utm_zone"], flight.meta["utm_letter"]) == ("10", "S")
    assert flight.meta["source"] == "capture_complete"
    assert flight.cameras["rgb_1"].rectified and not flight.cameras["multispec_1"].rectified
    rgb = flight.cameras["rgb_1"]
    assert np.array_equal(rgb.K, [[893.541, 0, 641.2], [0, 891.7, 401.9], [0, 0, 1]])
    assert np.array_equal(rgb.D, [0.0452, -0.0622, -0.00065, -0.00059, 0.0])
    assert np.allclose(rgb.T_cam_ins[:3, 3], [0.021811, -0.021906, 0.033318])
    assert np.allclose(rgb.T_cam_ins[:3, 0], [0.0, 1.0, 0.0])  # 90 deg about z

    frames = flight.frames["rgb_1"]
    for i in range(3):
        msg = message(i)
        o = msg.ins_pose_ned.orientation
        assert np.array_equal(frames.enh[i], [E - i, N + i, H + 0.1 * i])
        assert np.array_equal(frames.quat_xyzw[i], [o.x, o.y, o.z, o.w])
        assert frames.radalt[i] == 12.0 + i
        assert frames.image_path[i] == str(tmp_path / f"rgb_1_{1800000000 + i}.000000000.png")
        assert np.allclose(frames.times[i], [1800000100.0 + i, 1800000000.25 + i] * 2)
        # The stored pose puts the INS where the message said it was.
        T_ins_world = cv.ins_to_world(flight.ins_to_ned("rgb_1", i))
        assert np.allclose(T_ins_world[:3, 3], [E - i, N + i, H + 0.1 * i], atol=1e-9)

    lat_lon_east, lat_lon_north = utm.from_latlon(36.99, -122.06)[:2]
    assert np.allclose(flight.clicks[0, :2], [lat_lon_east, lat_lon_north])
    assert list(flight.click_tags) == [1, 1]
    assert (tmp_path / "rgb_1_1799999999.000000000.png").read_text() == "earlier image"


def test_restart_keeps_rows_and_ignores_duplicates(tmp_path):
    first = CaptureWriter(tmp_path)
    first.write(message(0), receipt_time=1.0)
    first.write(message(1), receipt_time=2.0)
    first.close()

    restarted = CaptureWriter(tmp_path)
    assert restarted.write(message(1), receipt_time=3.0) == ([], ["rgb_1", "multispec_1"])
    assert restarted.write(message(2), receipt_time=4.0) == (["rgb_1", "multispec_1"], [])
    restarted.close()

    flight = flightdb.load_flight(tmp_path)
    assert len(flight.frames["rgb_1"]) == 3
    assert flight.frames["rgb_1"].times[1, 0] == 2.0  # the original row, not the replay


def test_camera_filter(tmp_path):
    writer = CaptureWriter(tmp_path, cameras=["rgb_1"])
    assert writer.write(message(0), receipt_time=1.0) == (["rgb_1"], [])
    writer.close()
    assert set(flightdb.load_flight(tmp_path).cameras) == {"rgb_1"}


def test_changed_calibration_is_not_recorded(tmp_path):
    writer = CaptureWriter(tmp_path)
    writer.write(message(0), receipt_time=1.0)
    written, skipped = writer.write(message(1, fx=900.0), receipt_time=2.0)
    assert written == [] and skipped == ["rgb_1", "multispec_1"]
    writer.close()
    assert len(flightdb.load_flight(tmp_path).frames["rgb_1"]) == 1


def test_clicks_in_another_utm_zone_are_refused(tmp_path):
    rows, zone = read_clicks_csv(clicks_csv(tmp_path, [(36.99, -118.0)]))  # zone 11
    writer = CaptureWriter(tmp_path, rows, zone)
    with pytest.raises(ValueError, match="UTM zone"):
        writer.write(message(0), receipt_time=1.0)


def test_read_clicks_csv_takes_the_tag_from_the_last_character(tmp_path):
    rows, zone = read_clicks_csv(clicks_csv(tmp_path, [(36.99, -122.06)], tag="3"))
    assert zone == (10, "S")
    east, north, zone_num, zone_letter, z, z_msl, tag = rows[0]
    assert (zone_num, zone_letter, z, z_msl, tag) == (10, "S", 100.25, 132.8, 3)

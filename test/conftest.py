from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from birdseye import flightdb
from birdseye.geometry import conventions as cv

E, N, H = 584113.7441, 4093381.8420, 112.5
GROUND = 100.0  # every frame's radar ground plane, and the clicks' height


def _camera(name, rectified, D):
    return flightdb.CameraModel(
        name=name,
        K=np.array([[893.541, 0.0, 641.2], [0.0, 891.7, 401.9], [0.0, 0.0, 1.0]]),
        D=np.array(D),
        # Looks along INS body z (down); image x along body y.
        T_cam_ins=cv.homogeneous(
            Rotation.from_euler("z", 90.0, degrees=True).as_matrix(), [0.021811, -0.021906, 0.033318]
        ),
        width=1280,
        height=800,
        rectified=rectified,
    )


@pytest.fixture
def down_flight():
    """In-memory flight: two down-looking cameras (one rectified, one with
    strong distortion), 4 frames ~12.5 m above flat ground at z = GROUND, and
    a grid of clicks on that ground. The radar ranges put every frame's
    ground plane exactly at GROUND."""
    cameras = {
        "rgb_1": _camera("rgb_1", True, [0.0452036, -0.0621829, -0.000650561, -0.000590446, 0.0]),
        "wide_1": _camera("wide_1", False, [-0.28, 0.08, 0.0007, -0.0004, 0.0]),
    }
    n = 4
    enh = np.array([[E + i, N - 0.5 * i, H + 0.1 * i] for i in range(n)])
    quats = Rotation.from_euler("ZYX", [[10.0 * i, 2.0, -1.5] for i in range(n)], degrees=True).as_quat()
    frames = {}
    for name, cam in cameras.items():
        radalt = []
        for i in range(n):
            T_ins_ned = cv.ins_to_ned(enh[i, 1], enh[i, 0], -enh[i, 2], quats[i])
            cam_z = cv.cam_to_world(cv.ins_to_world(T_ins_ned), cam.T_cam_ins)[2, 3]
            radalt.append((cam_z - GROUND) / abs(T_ins_ned[2, 2]))
        frames[name] = flightdb.CameraFrames(
            enh=enh,
            quat_xyzw=quats,
            radalt=np.array(radalt),
            rtk_status=np.full(n, 3),
            ins_status=np.full(n, 3),
            image_path=[f"/data/flight/{name}_1800000000.{i:09d}.png" for i in range(n)],
            times=np.zeros((n, 4)),
        )
    grid = np.arange(-9.0, 10.0, 3.0)
    clicks = np.array([[E + dx, N + dy, GROUND] for dx in grid for dy in grid])
    return flightdb.Flight(Path("/data/flight"), {}, cameras, frames, clicks, np.ones(len(clicks), int))


def write_flight_db(flight, directory):
    """Store an in-memory Flight as a convention-2 flight_data.db in ``directory``."""
    con = flightdb.open_for_writing(directory / flightdb.DB_FILENAME, 10, "S", "capture_complete", "test")
    for cam in flight.cameras.values():
        flightdb.add_camera(con, cam)
    flightdb.add_clicks(con, [(e, n, 10, "S", h, h, int(t)) for (e, n, h), t in zip(flight.clicks, flight.click_tags)])
    for name, f in flight.frames.items():
        for i in range(len(f)):
            flightdb.add_frame(
                con, name, east=f.enh[i, 0], north=f.enh[i, 1], height=f.enh[i, 2], quat_xyzw=f.quat_xyzw[i],
                rtk_status=int(f.rtk_status[i]), ins_status=int(f.ins_status[i]), radalt=f.radalt[i],
                save_loc=f.image_path[i], cam_time1=0.0, cam_time2=0.0, ins_time1=0.0, ins_time2=0.0,
            )
    con.commit()
    con.close()
"""scripts/migrate_v1_db.py on synthetic v1 databases.

The v1 side is built only from v1 code paths: rows stored the way v1
sub_node stored them, labels.txt written by v1's projection, bound
(cv2.undistortPoints with v1's criteria) and inQuadrilateralCheck.
"""

import datetime
import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from birdseye import flightdb
from birdseye.geometry import legacy

E, N, H = 584113.7441, 4093381.8420, 112.5
GROUND = 100.0
K = [4264.494512341911, 4262.892739736864, 958.4594068961055, 592.50331737885]
D = [0.022260822576204587, 0.23806178514608484, -0.0002687374282941395, 0.00047904087115358045]
# 2025 T_cam_imu (pieranch parameters_flight_data, cam0 extrinsics).
T_CAM_IMU = [-0.9999596542962182, -0.0057975728568079475, -0.006861335785203803, 0.00572684955927241,
             0.005738992267174771, -0.999947176624343, 0.008526894438316786, 0.09686755356261537,
             -0.006910408638034564, 0.008487173261745827, 0.9999401052775512, 0.0033388945470177764,
             0.0, 0.0, 0.0, 1.0]
APRIL_16 = datetime.datetime(2025, 4, 16, 12, 0, tzinfo=ZoneInfo("America/Los_Angeles")).timestamp()


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "migrate_v1_db.py"
    spec = importlib.util.spec_from_file_location("migrate_v1_db", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def v1_inQuadrilateralCheck(frame, pts):
    """v1.0.0:birdseye/birdseye.py:429-444."""
    n = len(frame)
    frame = np.array(frame)
    ring = [(x + 1) % n for x in range(n)]
    tmp1 = frame[ring] - frame
    val = []
    for v in pts:
        tmp2 = np.array(v) - frame
        val.append(sum(int(tmp1[i][0] * tmp2[i][1] - tmp1[i][1] * tmp2[i][0]) >= 0 for i in range(n)))
    return [i == 4 for i in val]


def v1_inner_bound(Km, w, h, b=81.5):
    """birdseye.py:225-238 plus the undistortion of parseFlightDatabase."""
    quad = np.array([(b, b), (w - b - 1, b), (w - b - 1, h - b - 1), (b, h - b - 1)], dtype=np.float64)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 0.003)
    if hasattr(cv2, "undistortPointsIter"):
        out = cv2.undistortPointsIter(quad, Km, np.array(D), None, Km, criteria)
    else:
        out = cv2.undistortPoints(quad, Km, np.array(D), R=None, P=Km, criteria=criteria)
    return np.squeeze(out)


def write_v1_flight(directory, n=12, zone_columns=False, timestamp=APRIL_16):
    """A v1 database plus labels.txt in ``directory``; returns the qn2b quaternions."""
    directory.mkdir(parents=True)
    con = sqlite3.connect(directory / "flight_data.db")
    con.execute("CREATE TABLE parameters_flight_data(sensorID TEXT UNIQUE, resolution array, "
                "intrinsics1 array, intrinsics2 array, extrinsics array)")
    con.execute("INSERT INTO parameters_flight_data VALUES (?, ?, ?, ?, ?)",
                ("cam0", "[1920, 1200]", json.dumps(K), json.dumps(D), json.dumps(T_CAM_IMU)))
    con.execute("INSERT INTO parameters_flight_data VALUES ('ins', 'None', '[0.1, 0.2]', '[0.3, 0.4]', 'None')")
    con.execute("CREATE TABLE cam0_images_flight_data(x REAL, y REAL, z REAL, q REAL, u REAL, a REAL, t REAL, "
                "rtk_status INTEGER, ins_status INTEGER, radalt REAL, save_loc TEXT UNIQUE, cam_time1 REAL, "
                "cam_time2 REAL, ins_time1 REAL, ins_time2 REAL)")
    if zone_columns:
        con.execute("CREATE TABLE clicks_flight_data(x REAL, y REAL, zone_num INTEGER, zone_letter TEXT, "
                    "z REAL, z_msl REAL, tag INTEGER)")
    else:
        con.execute("CREATE TABLE clicks_flight_data(x REAL, y REAL, z REAL, z_msl REAL, tag INTEGER)")
    con.execute("CREATE TABLE ins_data_flight_data(x REAL, y REAL, z REAL, q REAL, u REAL, a REAL, t REAL, "
                "insStatus INTEGER, hdwStatus INTEGER, time1 REAL UNIQUE, time2 REAL)")

    grid = np.arange(-6.0, 7.0, 2.0)
    clicks = [(E + dx, N + dy) for dx in grid for dy in grid]
    for x, y in clicks:
        if zone_columns:
            con.execute("INSERT INTO clicks_flight_data VALUES (?, ?, 10, 'S', ?, ?, 0)", (x, y, GROUND, GROUND + 32))
        else:
            con.execute("INSERT INTO clicks_flight_data VALUES (?, ?, ?, ?, 0)", (x, y, GROUND, GROUND + 32))

    boresight = legacy.boresight_for(datetime.date(2025, 4, 16))
    T_IC = legacy.legacy_T_IC(T_CAM_IMU, boresight)
    Km = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.0]])
    quad = v1_inner_bound(Km, 1920, 1200)
    qn2b = Rotation.from_euler("ZYX", [[30.0 * i, 3.0 - i, 2.0 * np.sin(i)] for i in range(n)], degrees=True).as_quat()
    lines = []
    for i in range(n):
        qx, qy, qz, qw = qn2b[i]
        row = [E + 0.3 * i, N - 0.2 * i, H + 0.05 * i, qy, qx, -qz, qw]  # sub_node.py:413-416
        T_WC = legacy.legacy_T_WC(row, T_IC)
        cos = legacy.legacy_radar_altitude(row, 1.0)
        radalt = (T_WC[2, 3] - GROUND) / cos if i != 5 else 2.5  # frame 5 below 3 m
        rtk = 2 if i == 3 else 3
        save_loc = f"/home/mwmaster/parsed_flights/x/cam0_{int(timestamp) + i}.200000000.png"
        con.execute("INSERT INTO cam0_images_flight_data VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (*row, rtk, 3, radalt, save_loc, 0.0, 0.0, 0.0, 0.0))
        if rtk == 3 and legacy.legacy_radar_altitude(row, radalt) > 3.0:  # v1 autoProcess / annotator
            z = T_WC[2, 3] - legacy.legacy_radar_altitude(row, radalt)
            pts = np.column_stack([np.array(clicks), np.full(len(clicks), z)])
            px = legacy.legacy_project(Km, T_WC, pts)
            for (u, v), inside in zip(px.tolist(), v1_inQuadrilateralCheck(quad, px)):
                if inside:
                    lines.append(f"{i} {save_loc} {u},{v},1.0\n")
    con.commit()
    con.close()
    (directory / "labels.txt").write_text("".join(lines))
    return qn2b, len(lines)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def script():
    return load_script()


def test_dry_run_accepts_and_writes_nothing(tmp_path, script):
    flight = tmp_path / "2025_04_16" / "flight"
    _, n_labels = write_v1_flight(flight)
    assert n_labels > 20
    before = sha(flight / "flight_data.db")
    report = script.migrate_flight(flight, utm_override=(10, "S"), dry_run=True)
    assert report["status"].startswith("accepted"), report["status"]
    lab = report["checks"]["labels_txt"]
    assert lab["exact"] and lab["rows_v1"] == n_labels and lab["max_px"] < 1e-6
    assert report["checks"]["projection_px"] < 1e-6 and lab["check_labels_m"] < 1e-6
    assert sha(flight / "flight_data.db") == before
    assert not (flight / script.BACKUP_NAME).exists()


def test_migration_rewrites_in_place_and_keeps_a_backup(tmp_path, script):
    flight = tmp_path / "2025_04_16" / "flight"
    qn2b, _ = write_v1_flight(flight)
    before = sha(flight / "flight_data.db")
    assert script.main([str(flight), "--data-root", str(tmp_path), "--utm-zone", "10", "--utm-letter", "S"]) == 0

    assert sha(flight / script.BACKUP_NAME) == before
    migrated = flightdb.load_flight(flight)
    assert migrated.meta["source"] == "migrated_v1" and migrated.meta["rectified:cam0"] == "0"
    assert migrated.meta["boresight"] == "2025/04/03 to 2025/05/02" and migrated.meta["migrated_from_sha256"] == before
    assert np.array_equal(migrated.frames["cam0"].quat_xyzw, qn2b)
    assert list(migrated.cameras) == ["cam0"] and len(migrated.cameras["cam0"].D) == 5
    assert np.isclose(np.linalg.det(migrated.cameras["cam0"].T_cam_ins[:3, :3]), 1.0)
    assert migrated.frames["cam0"].image_path[0] == str(flight / Path(migrated.frames["cam0"].image_path[0]).name)
    with sqlite3.connect(flight / "flight_data.db") as con:
        assert con.execute("SELECT DISTINCT zone_num, zone_letter FROM clicks_flight_data").fetchall() == [(10, "S")]

    manifest = json.loads((tmp_path / "migration_manifest.json").read_text())
    entry = manifest["2025_04_16/flight"]
    assert entry["v1_sha256"] == before and entry["v2_sha256"] == sha(flight / "flight_data.db")

    again = script.migrate_flight(flight)
    assert again["status"] == "skipped: already convention 2"


def test_zone_from_clicks_and_conflicting_override(tmp_path, script):
    flight = tmp_path / "2025_04_16" / "flight"
    write_v1_flight(flight, zone_columns=True)
    assert script.migrate_flight(flight, dry_run=True)["status"].startswith("accepted")
    assert "zone" in script.migrate_flight(flight, utm_override=(11, "S"), dry_run=True)["status"]
    plain = tmp_path / "2025_04_16" / "plain"
    write_v1_flight(plain)
    assert "--utm-zone" in script.migrate_flight(plain, dry_run=True)["status"]


def test_dates_without_a_v1_boresight_are_refused(tmp_path, script):
    january = tmp_path / "2025_01_29" / "flight"
    write_v1_flight(january, timestamp=APRIL_16 - 77 * 86400)
    assert script.migrate_flight(january, utm_override=(10, "S"))["status"].startswith("refused: no v1 boresight")
    # Captured in the April campaign, but the directory says May 21 (another campaign).
    mislabelled = tmp_path / "2025_05_21" / "flight"
    write_v1_flight(mislabelled)
    status = script.migrate_flight(mislabelled, utm_override=(10, "S"))["status"]
    assert status.startswith("refused") and "2025/05/21" in status


def test_a_differing_backup_is_refused(tmp_path, script):
    flight = tmp_path / "2025_04_16" / "flight"
    write_v1_flight(flight)
    (flight / script.BACKUP_NAME).write_bytes(b"something else")
    report = script.migrate_flight(flight, utm_override=(10, "S"))
    assert report["status"].startswith("refused") and "differs" in report["status"]


def test_labels_mismatch_rejects_and_leaves_the_flight_untouched(tmp_path, script):
    flight = tmp_path / "2025_04_16" / "flight"
    write_v1_flight(flight)
    before = sha(flight / "flight_data.db")
    lines = (flight / "labels.txt").read_text().splitlines(True)
    idx, path, vals = lines[3].split()
    x, y, v = vals.split(",")
    lines[3] = f"{idx} {path} {float(x) + 0.01},{y},{v}\n"  # 0.01 px off
    (flight / "labels.txt").write_text("".join(lines))
    report = script.migrate_flight(flight, utm_override=(10, "S"))
    assert report["status"].startswith("rejected") and "1 not reproduced" in report["status"]
    assert sha(flight / "flight_data.db") == before and not (flight / script.BACKUP_NAME).exists()


def test_stale_labels_need_the_flag(tmp_path, script):
    flight = tmp_path / "2025_04_16" / "flight"
    write_v1_flight(flight)
    lines = (flight / "labels.txt").read_text().splitlines(True)
    (flight / "labels.txt").write_text("".join(lines[:5] + lines[6:] + lines[:3]))  # one row dropped, three repeated
    strict = script.migrate_flight(flight, utm_override=(10, "S"), dry_run=True)
    assert strict["status"].startswith("rejected") and "1 added" in strict["status"]
    lenient = script.migrate_flight(flight, utm_override=(10, "S"), dry_run=True, allow_stale_labels=True)
    assert lenient["status"].startswith("accepted")
    assert lenient["checks"]["labels_txt"]["rows_duplicate"] == 3

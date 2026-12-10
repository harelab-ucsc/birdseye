#!/usr/bin/env python3
"""Migrate v1 flight databases to convention 2, in place, keeping a
byte-identical backup (flight_data.v1.db).

Per flight directory (one camera, default cam0):

1. Flight date: from the first image's capture timestamp (file name, Pacific
   time). If the directory name holds a date, its boresight campaign must be
   the same. The v1 boresight for that date (birdseye.geometry.legacy) is
   folded into T_cam_ins; dates without a v1 campaign are refused.
2. On a working copy:
   - q, u, a, t -> the INS qn2b quaternion (x, y, z, w);
   - the parameters table -> one convention-2 row for the camera (T_cam_ins,
     distortion padded to 5 coefficients); v1's 'ins' and 'radalt' rows are
     dropped (they stay in the backup; v1 used neither for projection);
   - the clicks table gets zone columns if it lacks them (--utm-zone/--utm-letter);
   - meta_flight_data: convention 2, source migrated_v1, rectified:<camera> = 0
     (the stored 2025 images are not rectified), boresight, flight date,
     sha256 of the v1 file.
3. Acceptance on the working copy, else the flight is left untouched:
   - T_cam_ins recovered from every frame through both chains agrees
     (rotation <= 1e-9, translation <= 1e-8 m);
   - for every frame, the radar ground plane agrees with v1's to 1e-6 m and the
     clicks on it project to v1's pixels to 1e-3 px (clicks inside the frame);
   - labels.txt (pixels written by v1 birdseye.py, in its rectified frame) is
     reproduced row for row to 1e-3 px, with no rows added or missing;
   - labels.check_labels on labels.txt <= 0.02 m.
4. Unless --dry-run: copy flight_data.db -> flight_data.v1.db, check its
   sha256, replace flight_data.db with the working copy, and record the flight
   in <data root>/migration_manifest.json.

    python3 scripts/migrate_v1_db.py --data-root $BIRDSEYE_DATA_ROOT [--dry-run] <flight dir> ...
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from birdseye import flightdb, labels
from birdseye.evaluation import geospatial
from birdseye.geometry import legacy

PACIFIC = ZoneInfo("America/Los_Angeles")
BACKUP_NAME = "flight_data.v1.db"
ROTATION_TOL = 1e-9
TRANSLATION_TOL_M = 1e-8
GROUND_TOL_M = 1e-6
PIXEL_TOL = 1e-3
CHECK_LABELS_TOL_M = 0.02


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def capture_date(save_loc):
    """Date (Pacific) of the unix timestamp in an image file name."""
    m = re.search(r"_(\d{10})(?:\.\d+)?\.\w+$", save_loc)
    if not m:
        raise ValueError(f"no capture timestamp in {save_loc!r}")
    return datetime.datetime.fromtimestamp(int(m.group(1)), PACIFIC).date()


def directory_date(directory):
    """The YYYY_MM_DD date in the directory's path, or None."""
    for part in reversed(Path(directory).resolve().parts):
        m = re.fullmatch(r"(\d{4})_(\d{2})_(\d{2})", part)
        if m:
            return datetime.date(*map(int, m.groups()))
    return None


def choose_boresight(directory, first_save_loc):
    """(boresight, capture date, directory date); ValueError if the two dates
    fall in different campaigns or none covers the capture date."""
    captured = capture_date(first_save_loc)
    b = legacy.boresight_for(captured)
    named = directory_date(directory)
    if named is not None and named != captured:
        try:
            other = legacy.boresight_for(named)
        except ValueError:
            other = None
        if other != b:
            raise ValueError(
                f"captured {captured} ({b.label}) but the directory says {named} "
                f"({other.label if other else 'no campaign'})"
            )
    return b, captured, named


def convert(work, camera, boresight, utm, writer, v1_sha256, captured):
    """Rewrite the working copy ``work`` (a v1 database) as convention 2.

    Returns (T_cam_ins, legacy rows (x, y, z, q, u, a, t, radalt) as read)."""
    table = flightdb.images_table(camera)
    con = sqlite3.connect(str(work))
    try:
        res, intr1, intr2, extr = con.execute(
            "SELECT resolution, intrinsics1, intrinsics2, extrinsics FROM parameters_flight_data WHERE sensorID = ?",
            (camera,),
        ).fetchone()
        (width, height), (fx, fy, cx, cy) = json.loads(res), json.loads(intr1)
        D = list(json.loads(intr2)) + [0.0] * (5 - len(json.loads(intr2)))
        T_cam_ins = legacy.cam_to_ins_from_legacy(legacy.legacy_T_IC(json.loads(extr), boresight))
        rows = np.array(con.execute(f"SELECT x, y, z, q, u, a, t, radalt FROM {table} ORDER BY rowid").fetchall(),
                        dtype=np.float64)

        con.execute(f"UPDATE {table} SET q = u, u = q, a = -a")  # SET reads the old row
        con.execute("DELETE FROM parameters_flight_data")
        columns = [r[1] for r in con.execute("PRAGMA table_info(clicks_flight_data)")]
        if "zone_num" not in columns:
            con.execute("ALTER TABLE clicks_flight_data RENAME TO clicks_v1")
            con.execute("CREATE TABLE clicks_flight_data (x REAL, y REAL, zone_num INTEGER, "
                        "zone_letter TEXT, z REAL, z_msl REAL, tag INTEGER)")
            con.execute("INSERT INTO clicks_flight_data SELECT x, y, ?, ?, z, z_msl, tag FROM clicks_v1 ORDER BY rowid",
                        utm)
            con.execute("DROP TABLE clicks_v1")
        con.commit()
    finally:
        con.close()

    con = flightdb.open_for_writing(work, utm[0], utm[1], "migrated_v1", writer)
    try:
        flightdb.add_camera(con, flightdb.CameraModel(
            camera, np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]), np.array(D, dtype=np.float64),
            T_cam_ins, int(width), int(height), rectified=False,
        ))
        extra = {"boresight": boresight.label, "flight_date": captured.isoformat(), "migrated_from_sha256": v1_sha256}
        con.executemany("INSERT INTO meta_flight_data VALUES (?, ?)", extra.items())
        con.commit()
    finally:
        con.close()
    return T_cam_ins, rows


def utm_zone(db, override):
    """(zone_num, zone_letter) from the clicks table, or ``override`` if the
    table has no zone columns. ValueError if they disagree or are missing."""
    with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
        columns = [r[1] for r in con.execute("PRAGMA table_info(clicks_flight_data)")]
        zones = (set(con.execute("SELECT DISTINCT zone_num, zone_letter FROM clicks_flight_data"))
                 if "zone_num" in columns else set())
    if len(zones) > 1:
        raise ValueError(f"clicks span several UTM zones: {sorted(zones)}")
    if zones:
        zone = zones.pop()
        if override is not None and tuple(override) != tuple(zone):
            raise ValueError(f"clicks are in zone {zone}, --utm-zone/--utm-letter say {override}")
        return int(zone[0]), str(zone[1])
    if override is None:
        raise ValueError("the clicks table has no zone columns: pass --utm-zone and --utm-letter")
    return int(override[0]), str(override[1])


def compare_labels(rect, camera, v1):
    """labels.txt (``v1``) against the labels convention 2 reproduces on
    ``rect`` (the flight in v1's rectified pixel frame).

    Rows are matched by image file name, not frame index (the index goes stale
    when a database was regenerated after labelling), and within an image by
    pixel (<= PIXEL_TOL). Returns counts, the largest pixel difference of the
    matched rows, check_labels of the v1 rows, how far inside the bound the
    added rows lie, and ``exact``: every row reproduced, none added, same
    frame indices. Rows repeated verbatim (v1 appended a second run to the
    file) are counted as duplicates and do not break ``exact``.
    """
    paths = rect.frames[camera].image_path
    index = {Path(p).name: i for i, p in enumerate(paths)}
    ours = labels.labels_from_flight(rect, camera, labels.labelled_frames(rect, camera), labels.target_clicks(rect))
    by_frame = {}
    for k, f in enumerate(ours.frame_idx.tolist()):
        by_frame.setdefault(f, []).append(k)
    present = [k for k, p in enumerate(v1.image_path) if Path(p).name in index]
    frame_of = np.array([index[Path(v1.image_path[k]).name] for k in present], dtype=np.int64)
    matched, max_px, not_reproduced, duplicate = set(), 0.0, 0, 0
    for k, f in zip(present, frame_of.tolist()):
        cand = by_frame.get(f, [])
        d = np.linalg.norm(ours.xy[cand] - v1.xy[k], axis=1) if cand else np.array([np.inf])
        j = int(np.argmin(d))
        if d[j] > PIXEL_TOL:
            not_reproduced += 1
        elif cand[j] in matched:
            duplicate += 1
        else:
            matched.add(cand[j])
            max_px = max(max_px, float(d[j]))
    stale_index = int(np.sum(frame_of != v1.frame_idx[present]))
    v1_present = labels.Labels(frame_of, [paths[f] for f in frame_of], v1.xy[present], v1.value[present])
    added = sorted(set(range(len(ours))) - matched)
    quad = geospatial.camera_bound(rect.cameras[camera], geospatial.V1_BUFFER_PX)
    out = {
        "rows_v1": len(v1),
        "rows_duplicate": duplicate,
        "rows_reproduced": len(ours),
        "rows_image_missing": len(v1) - len(present),
        "rows_stale_index": stale_index,
        "rows_not_reproduced": not_reproduced,
        "rows_added": len(added),
        "added_max_px_inside_bound": float(_depth_inside(quad, ours.xy[added]).max()) if added else None,
        "max_px": max_px,
        "check_labels_m": labels.check_labels(rect, camera, v1_present),
    }
    out["exact"] = not (out["rows_image_missing"] or stale_index or not_reproduced or out["rows_added"])
    return out


def _depth_inside(quad, points):
    """Distance (px) from each point to the nearest edge of a convex quad."""
    edges = np.roll(quad, -1, axis=0) - quad
    rel = points[:, None, :] - quad[None]
    cross = edges[:, 0] * rel[..., 1] - edges[:, 1] * rel[..., 0]
    return (cross / np.linalg.norm(edges, axis=1)).min(axis=1)


def accept(work, camera, T_cam_ins, rows, T_IC, labels_path, allow_stale_labels=False):
    """The acceptance checks on the migrated working copy. Returns a dict
    with every measured value and the list of failures.

    labels.txt must be reproduced exactly, or with ``allow_stale_labels`` (a
    labels.txt written by an older v1 under other frame or bound rules) every
    v1 row whose image is in the database must be reproduced; added rows and
    rows of images no longer in the database are then only reported."""
    flight = flightdb.load_flight(work)
    rect = flight.with_rectified_pixels()  # v1 projected without distortion
    cam = flight.cameras[camera]
    out = {"frames": len(rows), "failures": []}

    rot = trans = 0.0
    ground = pixel = 0.0
    frame_quad = geospatial.bound(cam.width, cam.height, 0)
    clicks_en = flight.clicks[:, :2]
    for i, row in enumerate(rows):
        T = legacy.cam_to_ins_from_row(row[:7], T_IC)
        rot = max(rot, float(np.abs(T[:3, :3] - T_cam_ins[:3, :3]).max()))
        trans = max(trans, float(np.abs(T[:3, 3] - T_cam_ins[:3, 3]).max()))
        T_WC = legacy.legacy_T_WC(row[:7], T_IC)
        z = T_WC[2, 3] - legacy.legacy_radar_altitude(row[:7], row[7])
        ground = max(ground, abs(rect.ground_z(camera, i) - z))
        if len(clicks_en):
            pts = np.column_stack([clicks_en, np.full(len(clicks_en), z)])
            ref = legacy.legacy_project(cam.K, T_WC, pts)
            ours, _ = rect.project(camera, i, pts)
            inside = geospatial.in_quad(frame_quad, ref)
            if inside.any():
                pixel = max(pixel, float(np.abs(ours[inside] - ref[inside]).max()))
    out.update(cam_to_ins_rotation=rot, cam_to_ins_translation_m=trans, ground_m=ground, projection_px=pixel)
    if rot > ROTATION_TOL or trans > TRANSLATION_TOL_M:
        out["failures"].append(f"T_cam_ins varies across frames (rotation {rot:.3g}, translation {trans:.3g} m)")
    if ground > GROUND_TOL_M:
        out["failures"].append(f"radar ground plane differs from v1 by {ground:.3g} m")
    if pixel > PIXEL_TOL:
        out["failures"].append(f"click projection differs from v1 by {pixel:.3g} px")

    if labels_path is None or not labels_path.exists():
        out["labels_txt"] = None
        return out
    lab = out["labels_txt"] = compare_labels(rect, camera, labels.read_labels(labels_path))
    if not lab["exact"]:
        what = (f"labels.txt: {lab['rows_v1']} rows ({lab['rows_image_missing']} of images not in the database, "
                f"{lab['rows_stale_index']} with another frame index, {lab['rows_not_reproduced']} not reproduced), "
                f"{lab['rows_added']} added")
        if not allow_stale_labels or lab["rows_not_reproduced"]:
            out["failures"].append(what)
        else:
            out["warnings"] = [what]
    if not lab["check_labels_m"] <= CHECK_LABELS_TOL_M:
        out["failures"].append(f"check_labels {lab['check_labels_m']:.3g} m")
    return out


def migrate_flight(directory, camera="cam0", utm_override=None, dry_run=False, allow_stale_labels=False):
    """Migrate one flight directory. Returns its report (a manifest entry)."""
    directory = Path(directory).resolve()
    db = directory / flightdb.DB_FILENAME
    report = {"flight": str(directory), "camera": camera, "dry_run": dry_run}
    with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
        if con.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta_flight_data'").fetchone():
            report["status"] = "skipped: already convention 2"
            return report
        first = con.execute(f"SELECT save_loc FROM {flightdb.images_table(camera)} ORDER BY rowid LIMIT 1").fetchone()
    backup = directory / BACKUP_NAME
    v1_sha = sha256(db)
    report["v1_sha256"] = v1_sha
    if backup.exists() and sha256(backup) != v1_sha:
        report["status"] = f"refused: {BACKUP_NAME} exists and differs from {flightdb.DB_FILENAME}"
        return report
    try:
        boresight, captured, named = choose_boresight(directory, first[0])
        utm = utm_zone(db, utm_override)
    except ValueError as e:
        report["status"] = f"refused: {e}"
        return report
    report.update(boresight=boresight.label, capture_date=captured.isoformat(),
                  directory_date=named.isoformat() if named else None, utm=list(utm))

    with tempfile.TemporaryDirectory(dir=None if dry_run else directory) as tmp:
        work = Path(tmp) / flightdb.DB_FILENAME
        shutil.copyfile(db, work)
        writer = f"migrate_v1_db {flightdb.source_version()}"
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
            extr = con.execute("SELECT extrinsics FROM parameters_flight_data WHERE sensorID = ?", (camera,)).fetchone()
        T_IC = legacy.legacy_T_IC(json.loads(extr[0]), boresight)
        T_cam_ins, rows = convert(work, camera, boresight, utm, writer, v1_sha, captured)
        report["T_cam_ins"] = T_cam_ins.tolist()
        report["checks"] = accept(work, camera, T_cam_ins, rows, T_IC, directory / "labels.txt", allow_stale_labels)
        if report["checks"]["failures"]:
            report["status"] = "rejected: " + "; ".join(report["checks"]["failures"])
            return report
        if dry_run:
            report["status"] = "accepted (dry run, nothing written)"
            return report
        if not backup.exists():
            shutil.copyfile(db, backup)
        if sha256(backup) != v1_sha:
            report["status"] = f"refused: {BACKUP_NAME} does not match the original"
            return report
        os.replace(work, db)
    report["v2_sha256"] = sha256(db)
    report["status"] = "migrated"
    report["migrated_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flights", nargs="+", type=Path, help="flight directories")
    p.add_argument("--data-root", type=Path, default=os.environ.get("BIRDSEYE_DATA_ROOT"),
                   help="holds migration_manifest.json (default: $BIRDSEYE_DATA_ROOT)")
    p.add_argument("--camera", default="cam0")
    p.add_argument("--utm-zone", type=int, help="for clicks tables without zone columns")
    p.add_argument("--utm-letter", help="for clicks tables without zone columns")
    p.add_argument("--dry-run", action="store_true", help="check everything, write nothing")
    p.add_argument("--allow-stale-labels", action="store_true",
                   help="accept a labels.txt from older v1 rules if every row of it is reproduced")
    args = p.parse_args(argv)
    if args.data_root is None and not args.dry_run:
        p.error("--data-root (or $BIRDSEYE_DATA_ROOT) is required to record the manifest")
    override = (args.utm_zone, args.utm_letter) if args.utm_zone is not None else None

    manifest_path = None if args.dry_run else Path(args.data_root) / "migration_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path and manifest_path.exists() else {}
    failed = 0
    for flight in args.flights:
        report = migrate_flight(flight, args.camera, override, args.dry_run, args.allow_stale_labels)
        checks = report.get("checks", {})
        lab = checks.get("labels_txt") or {}
        print(f"{flight}: {report['status']}")
        if checks:
            print(f"    T_cam_ins spread rot {checks['cam_to_ins_rotation']:.2g} trans {checks['cam_to_ins_translation_m']:.2g} m, "
                  f"ground {checks['ground_m']:.2g} m, projection {checks['projection_px']:.2g} px")
        if lab:
            print(f"    labels.txt {lab['rows_v1']} rows ({lab['rows_duplicate']} duplicates): "
                  f"{lab['rows_image_missing']} image missing, {lab['rows_stale_index']} stale index, "
                  f"{lab['rows_not_reproduced']} not reproduced, {lab['rows_added']} added "
                  f"(<= {lab['added_max_px_inside_bound']} px inside the bound); "
                  f"max {lab['max_px']:.2g} px, check_labels {lab['check_labels_m']:.2g} m")
        for w in checks.get("warnings", []):
            print(f"    warning: {w}")
        if report["status"] == "migrated":
            key = (str(Path(report["flight"]).relative_to(Path(args.data_root).resolve()))
                   if Path(report["flight"]).is_relative_to(Path(args.data_root).resolve()) else report["flight"])
            manifest[key] = report
            manifest_path.write_text(json.dumps(manifest, indent=1))
        elif not report["status"].startswith(("accepted", "skipped")):
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

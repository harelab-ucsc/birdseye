"""ROS 2 node that records ``CaptureComplete`` messages into a convention-2
``flight_data.db``.

This replaces the SQL half of the v1 ``sub_node``: ``stream_processor``
already saves the images and publishes one ``birdseye_msgs/CaptureComplete``
per PPS cycle on ``/sync/capture_complete``; this node turns each message into
one row per camera. Unlike ``sub_node`` it never deletes anything, and it can
be restarted mid-flight: rows already in the database are kept and duplicates
are ignored.

Parameters
----------
save_dir           Directory holding the images (stream_processor's
                   ``dir_name``). The database is written there.
click_filepath     Survey clicks CSV (lat, lon, height, height_msl, ..., tag
                   as the last character of the last column). Empty: no clicks.
cameras            Cameras to record. Empty: every camera in the message.
rectified_cameras  Cameras whose images stream_processor undistorts
                   (``cv2.remap``). Default: rgb_1..rgb_4.

Message -> database mapping (see ``birdseye.flightdb`` for the schema)
-------------------------------------------------------------------
ins_pose_ned.position (N, E, -h)  -> x = E, y = N, z = h
ins_pose_ned.orientation (qn2b)   -> q, u, a, t = x, y, z, w
rad_altitude.altitude             -> radalt
header.stamp (PPS)                -> cam_time2, ins_time2
receipt time on this node         -> cam_time1, ins_time1
<save_dir>/<image_filename>       -> save_loc
CameraCapture fx, fy, cx, cy, k1, k2, p1, p2, k3, cam_pose_ins
                                  -> parameters row (first message per camera)

The ROS-free part (``CaptureWriter``) does all of the above; the node only
adds the subscription, so the mapping is testable without ROS.
"""

import csv
import os
import subprocess
import time

import numpy as np
import utm
from scipy.spatial.transform import Rotation

from birdseye import flightdb
from birdseye.geometry import conventions

try:
    import rclpy
    from rclpy.node import Node
except ImportError:  # tests and non-ROS machines import CaptureWriter only
    rclpy = None
    Node = object

DEFAULT_RECTIFIED = ["rgb_1", "rgb_2", "rgb_3", "rgb_4"]


def read_clicks_csv(path):
    """Survey CSV -> rows for ``flightdb.add_clicks``, plus the UTM zone.

    Same parsing as v1 ``sub_node.csv_read``: lat, lon, height, height_msl in
    columns 0-3 and the tag in the last character of the last column.
    """
    rows = []
    zones = set()
    with open(path) as f:
        for line in csv.reader(f):
            if not line:
                continue
            east, north, zone_num, zone_letter = utm.from_latlon(float(line[0]), float(line[1]))
            zones.add((zone_num, zone_letter))
            rows.append(
                (east, north, zone_num, zone_letter, float(line[2]), float(line[3]), int(line[-1][-1]))
            )
    if len(zones) > 1:
        raise ValueError(f"{path}: clicks span several UTM zones {sorted(zones)}")
    return rows, (zones.pop() if zones else None)


def camera_model(capture, rectified):
    """CameraCapture -> flightdb.CameraModel."""
    p = capture.cam_pose_ins
    T_cam_ins = conventions.homogeneous(
        Rotation.from_quat(
            [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
        ).as_matrix(),
        [p.position.x, p.position.y, p.position.z],
    )
    return flightdb.CameraModel(
        name=capture.camera_name,
        K=np.array(
            [[capture.fx, 0.0, capture.cx], [0.0, capture.fy, capture.cy], [0.0, 0.0, 1.0]]
        ),
        D=np.array([capture.k1, capture.k2, capture.p1, capture.p2, capture.k3]),
        T_cam_ins=T_cam_ins,
        width=int(capture.width),
        height=int(capture.height),
        rectified=rectified,
    )


def same_camera(a, b):
    return (
        a.name == b.name
        and np.array_equal(a.K, b.K)
        and np.array_equal(a.D, b.D)
        and np.array_equal(a.T_cam_ins, b.T_cam_ins)
        and (a.width, a.height, a.rectified) == (b.width, b.height, b.rectified)
    )


def source_version():
    """``git describe`` of this source tree, or "unknown" for an installed copy."""
    try:
        out = subprocess.run(
            ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "describe", "--always", "--dirty"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class CaptureWriter:
    """Writes CaptureComplete messages into ``<save_dir>/flight_data.db``.

    The database is opened on the first message, because the UTM zone comes
    from the message. Each ``write`` commits once.
    """

    def __init__(self, save_dir, click_rows=(), click_zone=None, cameras=(), rectified_cameras=()):
        self.save_dir = os.path.abspath(save_dir)
        self.click_rows = list(click_rows)
        self.click_zone = click_zone
        self.cameras = set(cameras)
        self.rectified_cameras = set(rectified_cameras)
        self.con = None
        self.known = {}  # camera name -> CameraModel stored in the database

    def _open(self, msg):
        zone = (int(msg.utm_number), msg.utm_letter)
        if self.click_zone is not None and tuple(self.click_zone) != zone:
            raise ValueError(f"clicks are in UTM zone {self.click_zone}, the flight is in {zone}")
        self.con = flightdb.open_for_writing(
            os.path.join(self.save_dir, flightdb.DB_FILENAME),
            utm_zone=zone[0],
            utm_letter=zone[1],
            source="capture_complete",
            writer=f"flight_db_node {source_version()}",
        )
        flightdb.add_clicks(self.con, self.click_rows)

    def write(self, msg, receipt_time):
        """Record one message. Returns (written, skipped) lists of camera names.

        A camera is skipped if its frame is already stored, or if its
        parameters differ from the ones stored for it (that would silently
        attach frames to the wrong calibration).
        """
        if self.con is None:
            self._open(msg)
        pps = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pose = msg.ins_pose_ned
        o = pose.orientation
        written, skipped = [], []
        for capture in msg.cameras:
            name = capture.camera_name
            if self.cameras and name not in self.cameras:
                continue
            model = camera_model(capture, rectified=name in self.rectified_cameras)
            if name not in self.known:
                flightdb.add_camera(self.con, model)  # raises if stored differently
                self.known[name] = model
            elif not same_camera(model, self.known[name]):
                skipped.append(name)
                continue
            inserted = flightdb.add_frame(
                self.con,
                name,
                east=pose.position.y,
                north=pose.position.x,
                height=-pose.position.z,
                quat_xyzw=(o.x, o.y, o.z, o.w),
                rtk_status=msg.rtk_status,
                ins_status=msg.ins_status,
                radalt=msg.rad_altitude.altitude,
                save_loc=os.path.join(self.save_dir, capture.image_filename),
                cam_time1=receipt_time,
                cam_time2=pps,
                ins_time1=receipt_time,
                ins_time2=pps,
            )
            (written if inserted else skipped).append(name)
        self.con.commit()
        return written, skipped

    def close(self):
        if self.con is not None:
            self.con.close()
            self.con = None


class FlightDbNode(Node):
    def __init__(self):
        super().__init__("flight_db_node")
        from birdseye_msgs.msg import CaptureComplete  # only needed when running

        self.declare_parameter("save_dir", "")
        self.declare_parameter("click_filepath", "")
        self.declare_parameter("cameras", [""])
        self.declare_parameter("rectified_cameras", DEFAULT_RECTIFIED)
        save_dir = self.get_parameter("save_dir").value
        if not save_dir:
            raise ValueError("parameter save_dir is required")
        click_path = self.get_parameter("click_filepath").value
        cameras = [c for c in self.get_parameter("cameras").value if c]

        rows, zone = read_clicks_csv(click_path) if click_path else ([], None)
        self.get_logger().info(f"{len(rows)} clicks from {click_path or '(none)'}")
        self.writer = CaptureWriter(
            save_dir,
            click_rows=rows,
            click_zone=zone,
            cameras=cameras,
            rectified_cameras=self.get_parameter("rectified_cameras").value,
        )
        self.create_subscription(CaptureComplete, "/sync/capture_complete", self._callback, 10)
        self.get_logger().info(f"Recording into {os.path.join(save_dir, flightdb.DB_FILENAME)}")

    def _callback(self, msg):
        try:
            written, skipped = self.writer.write(msg, time.time())
        except Exception as e:  # keep recording later captures
            self.get_logger().error(f"capture not recorded: {e}")
            return
        if skipped:
            self.get_logger().warn(f"skipped {skipped} (duplicate frame or changed calibration)")
        self.get_logger().debug(f"recorded {written}")

    def destroy_node(self):
        self.writer.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = FlightDbNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

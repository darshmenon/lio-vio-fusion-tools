#!/usr/bin/env python3
"""Copy selected topics of a ROS2 bag, filling IMU gaps by interpolation.
Gaps (dt > gap_factor * nominal period) get synthetic samples at the nominal period: accel/gyro linear, orientation slerp.
Usage (ROS2 sourced): fill_imu_gaps.py IN_BAG OUT_BAG [--imu /imu] [--topics /points /imu /gt_odom /clock] [--period 0.01] [--gap-factor 1.5]
Prints how many gaps were found/filled, the largest gap, and how many samples were inserted."""
import argparse
import copy
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation as R, Slerp

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("inb"); ap.add_argument("outb"); ap.add_argument("--imu", default="/imu")
ap.add_argument("--topics", nargs="+", default=["/points", "/imu", "/gt_odom", "/clock"])
ap.add_argument("--period", type=float, default=0.01); ap.add_argument("--gap-factor", type=float, default=1.5)
a = ap.parse_args()

r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=a.inb, storage_id=""), rosbag2_py.ConverterOptions("", ""))
tt = [t for t in r.get_all_topics_and_types() if t.name in a.topics]
w = rosbag2_py.SequentialWriter()
w.open(rosbag2_py.StorageOptions(uri=a.outb, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
for t in tt:
    w.create_topic(t)
imu_cls = get_message(next(t.type for t in tt if t.name == a.imu))
st = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
prev, gaps, inserted, biggest = None, 0, 0, 0.0
pending = []  # synthetic IMU messages are written when the next real one arrives (needs both ends)
while r.has_next():
    name, data, ts = r.read_next()
    if name not in a.topics:
        continue
    if name == a.imu:
        m = deserialize_message(data, imu_cls)
        if prev is not None and st(m) - st(prev) > a.gap_factor * a.period:
            gap = st(m) - st(prev); gaps += 1; biggest = max(biggest, gap)
            n = int(round(gap / a.period)) - 1
            sl = Slerp([0, 1], R.from_quat([[prev.orientation.x, prev.orientation.y, prev.orientation.z, prev.orientation.w],
                                            [m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w]]))
            for k in range(1, n + 1):
                f = k / (n + 1); s = copy.deepcopy(prev); tk = st(prev) + f * gap
                s.header.stamp.sec = int(tk); s.header.stamp.nanosec = int(round((tk - int(tk)) * 1e9))
                for fld in ("angular_velocity", "linear_acceleration"):
                    for ax in "xyz":
                        setattr(getattr(s, fld), ax, (1 - f) * getattr(getattr(prev, fld), ax) + f * getattr(getattr(m, fld), ax))
                q = sl(f).as_quat(); s.orientation.x, s.orientation.y, s.orientation.z, s.orientation.w = map(float, q)
                w.write(name, serialize_message(s), int(tk * 1e9)); inserted += 1
        prev = m
    w.write(name, data, ts)
print(f"wrote {a.outb}: gaps filled {gaps}, largest gap {biggest:.3f} s, synthetic IMU samples inserted {inserted}")

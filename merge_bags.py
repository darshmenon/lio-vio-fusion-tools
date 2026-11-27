#!/usr/bin/env python3
"""Merge selected topics from several ROS2 bags into one bag, ordered by record timestamp.
Usage (ROS2 sourced): merge_bags.py OUT_BAG BAG:/topic1,/topic2 [BAG:/topicA ...]
Append @stamp to a spec to use each message's header.stamp as its record time (for bags recorded with wall-clock
timestamps that must line up with a sim-time bag). Topics without a header are skipped for that spec.
Example: merge_bags.py out orig_bag:/joint_states,/imu/data,/odom,/clock est_bag:/rko_lio/odom@stamp
All bags must share a time base (e.g. all recorded with sim time)."""
import heapq
import sys
import rosbag2_py

out, specs = sys.argv[1], sys.argv[2:]
if not specs:
    sys.exit(__doc__)
w = rosbag2_py.SequentialWriter()
w.open(rosbag2_py.StorageOptions(uri=out, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
made = set()


def gen(spec):
    path, topics = spec.rsplit(":", 1); restamp = topics.endswith("@stamp"); topics = topics.removesuffix("@stamp"); want = set(topics.split(","))
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import glob, os
    r = rosbag2_py.SequentialReader()
    try:
        r.open(rosbag2_py.StorageOptions(uri=path, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    except RuntimeError:  # recorder killed before metadata.yaml was written: open the .db3 directly
        db = sorted(glob.glob(os.path.join(path, "*.db3")))[0]
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=db, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    for t in r.get_all_topics_and_types():
        if t.name in want and t.name not in made:
            w.create_topic(t); made.add(t.name)
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    cls = {}
    while r.has_next():
        n, d, ts = r.read_next()
        if n in want:
            if restamp:
                cls.setdefault(n, get_message(types[n]))
                m = deserialize_message(d, cls[n]); h = m.header.stamp if hasattr(m, "header") else m.clock  # /clock has no header
                ts = h.sec * 10**9 + h.nanosec
            yield ts, n, d


k = 0
for ts, n, d in heapq.merge(*[gen(s) for s in specs], key=lambda x: x[0]):
    w.write(n, d, ts); k += 1
print(f"wrote {out}: {k} messages, topics {sorted(made)}")

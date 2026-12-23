"""The ROS imports are stubbed: only the math is exercised, not the node wiring."""
import os
import sys
import types
from unittest import mock

import pytest

pytest.importorskip("scipy")
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
stubs = {n: types.ModuleType(n) for n in ("rclpy", "rclpy.node", "rclpy.qos", "rclpy.serialization", "nav_msgs",
                                          "nav_msgs.msg", "rosbag2_py", "rosidl_runtime_py", "rosidl_runtime_py.utilities")}
stubs["rclpy.node"].Node = object
stubs["rclpy.qos"].qos_profile_sensor_data = None
stubs["rclpy.serialization"].deserialize_message = None
stubs["rosidl_runtime_py.utilities"].get_message = None


class Odometry:
    def __init__(self):
        ns = types.SimpleNamespace
        self.header = ns(stamp=ns(sec=0, nanosec=0))
        self.child_frame_id = ""
        self.pose = ns(pose=ns(position=ns(x=0.0, y=0.0, z=0.0), orientation=ns(x=0.0, y=0.0, z=0.0, w=1.0)), covariance=[0.0] * 36)
        self.twist = ns(twist=ns(linear=ns(x=0.0), angular=ns(z=0.0)), covariance=[0.0] * 36)


stubs["nav_msgs.msg"].Odometry = Odometry
with mock.patch.dict(sys.modules, stubs):
    import calibrate_covariance as cal
    import odom_health_gate as ohg


def test_robust_std_ignores_an_outlier():
    assert cal.robust_std(np.array([1.0, 2.0, 3.0, 4.0, 1000.0])) == pytest.approx(1.4826)


def test_body_vel_straight_line():
    t = np.arange(0, 3, 0.1)
    p = np.column_stack([0.5 * t, 0 * t, 0 * t])
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
    _, v, w = cal.body_vel(t, p, q)
    assert v == pytest.approx(0.5) and w == pytest.approx(0.0)


def gate():
    g = ohg.Gate.__new__(ohg.Gate)
    g.p = dict(lio_sigma_pos=0.05, lio_sigma_rot=0.05, wheel_sigma_v=0.05, wheel_sigma_w=0.05, tol_v=0.05, tol_w=0.05,
               max_speed=3.0, stale_s=1.0, hold_s=2.0, ema_alpha=0.5)
    g.adaptive, g.ev2, g.ew2, g.rv, g.rw = True, 0.0, 0.0, 0.0, 0.0
    g.prev = g.v_l = g.w_l = None
    g.t_l = g.bad_until = -1e9
    g.n_jump = g.n_lio = g.n_w = 0
    g.out = []
    g.pub_l = g.pub_w = types.SimpleNamespace(publish=g.out.append)
    return g


def msg(t, x=0.0, vx=0.0):
    m = Odometry()
    m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
    m.pose.pose.position.x, m.twist.twist.linear.x = x, vx
    return m


def test_lio_jump_is_distrusted():
    g = gate()
    g.on_lio(msg(0.0))
    g.on_lio(msg(0.1, x=0.05))
    assert g.out[-1].pose.covariance[0] == pytest.approx(0.05 ** 2)
    g.on_lio(msg(0.2, x=5.0))
    assert g.out[-1].pose.covariance[0] == pytest.approx(1e6) and g.n_jump == 1


def test_wheel_slip_inflates_variance():
    g = gate()
    for i in range(5):
        g.on_lio(msg(i * 0.1, x=i * 0.05))
    g.on_wheel(msg(0.4, vx=0.5))
    honest = g.out[-1].twist.covariance[0]
    g.on_wheel(msg(0.45, vx=1.5))
    assert honest == pytest.approx(0.05 ** 2) and g.out[-1].twist.covariance[0] > 10 * honest

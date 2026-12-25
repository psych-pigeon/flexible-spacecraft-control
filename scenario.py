"""Fixed-target link geometry and prescribed slew reference."""

from dataclasses import dataclass
from math import atan2, cos, radians, sin

import numpy as np


@dataclass(frozen=True)
class FixedTarget:
    slew_deg: float
    slew_duration_s: float
    link_open_s: float
    link_close_s: float
    dwell_s: float
    pointing_tolerance_deg: float
    wheel_power_before_link_w: float
    wheel_power_during_link_w: float
    physics_dt_s: float
    feedforward_inertia_kg_m2: float
    attitude_kp_nm_rad: float
    rate_kd_nm_s_rad: float

    @property
    def target_rotation(self):
        angle = radians(self.slew_deg)
        return np.array([[cos(angle), -sin(angle), 0],
                         [sin(angle), cos(angle), 0],
                         [0, 0, 1]])

    def in_link_window(self, time):
        return self.link_open_s <= time <= self.link_close_s

    def available_wheel_power(self, time):
        if self.in_link_window(time):
            return self.wheel_power_during_link_w
        return self.wheel_power_before_link_w

    def yaw_reference(self, time):
        # Quintic yaw reference starts and ends at zero rate and acceleration.
        duration = self.slew_duration_s
        s = min(time / duration, 1.0)
        angle = radians(self.slew_deg)
        yaw = angle * s**3 * (10 - 15*s + 6*s*s)
        rate = angle * 30*s*s*(1 - s)**2 / duration
        acceleration = angle * 60*s*(1 - s)*(1 - 2*s) / duration**2
        return yaw, rate, acceleration

    def motor_torque(self, time, attitude, angular_rate):
        yaw, rate, acceleration = self.yaw_reference(time)
        measured_yaw = atan2(attitude[1, 0], attitude[0, 0])
        error = yaw - measured_yaw
        bus_torque = (
            self.feedforward_inertia_kg_m2 * acceleration
            + self.attitude_kp_nm_rad * atan2(sin(error), cos(error))
            + self.rate_kd_nm_s_rad * (rate - angular_rate[2])
        )
        return -bus_torque

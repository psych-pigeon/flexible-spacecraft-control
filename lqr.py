"""Discrete-time LQR for the three-axis flexible-spacecraft slew."""

import numpy as np
from scipy.linalg import block_diag, solve_discrete_are
from scipy.spatial.transform import Rotation

from mpc import elastic_discretization, SLEW_RATE_WEIGHT, SLEW_INPUT_WEIGHT


class SlewLQR:
    """Regulate the linearized rigid and elastic state about the stationary target."""

    def __init__(self, model, settings):
        self.target = Rotation.from_euler("xyz", settings.target_rpy_deg, degrees=True)
        self.dt = dt = settings.control_dt_s
        self.torque_limit = settings.torque_limit_nm
        self.momentum_limit = settings.momentum_limit_nms
        elastic_a, elastic_b, self.scale, self.omega = elastic_discretization(model, dt, 2e-4)
        inverse_inertia = model["rigid_inverse_inertia"]
        eye = np.eye(3)
        rigid_a = np.block([[eye, dt * eye], [np.zeros((3, 3)), eye]])
        a = block_diag(rigid_a, elastic_a)
        # The input is normalized wheel torque. The bus feels its reaction.
        b = -self.torque_limit * np.vstack((0.5 * dt**2 * inverse_inertia,
                                             dt * inverse_inertia, elastic_b))
        # Reconstruct bus rotation-vector error and rate from the modal state.
        flex_angle = model["bus_modes"][3:] * self.scale
        output = np.column_stack((np.eye(6), block_diag(flex_angle, flex_angle * self.omega)))
        # A small rotation vector produces a quaternion-vector error of half its size.
        q = output.T @ block_diag(0.25 * eye, SLEW_RATE_WEIGHT * eye) @ output
        r = SLEW_INPUT_WEIGHT * eye
        p = solve_discrete_are(a, b, q, r)
        self.gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)

    def command(self, state):
        attitude = Rotation.from_quat(state.quaternion_xyzw)
        error = (self.target.inv() * attitude).as_rotvec()
        x = np.r_[error, state.angular_rate, state.modal_position / self.scale,
                  state.modal_velocity / (self.scale * self.omega)]
        requested = -self.torque_limit * (self.gain @ x)
        # Intersect torque limits with the interval that keeps the next wheel
        # momentum feasible throughout the constant-torque hold.
        lower = np.maximum(-self.torque_limit, (-self.momentum_limit - state.wheel_momentum) / self.dt)
        upper = np.minimum(self.torque_limit, (self.momentum_limit - state.wheel_momentum) / self.dt)
        return np.clip(requested, lower, upper)

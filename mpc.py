"""Plan a constrained three-axis fixed-attitude handover with the elastic ROM."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation, Slerp

from scenario import FixedTarget


ROOT = Path(__file__).resolve().parent
DEFAULT_CASE = ROOT / "config/cases/fixed_target_30deg.json"
DEFAULT_LIMITS = ROOT / "config/cases/nominal_mpc.json"
DEFAULT_MODEL = ROOT / "models/modal_rom_three_axis_v1.npz"
SLEW_RATE_WEIGHT = 0.04
SLEW_INPUT_WEIGHT = 0.001


@dataclass(frozen=True)
class ControlLimits:
    control_dt_s: float
    acquisition_s: float
    torque_limit_nm: float
    momentum_limit_nms: float
    energy_limit_j: float
    strain_limit: float
    target_rpy_deg: tuple[float, float, float]


@dataclass
class PlanningState:
    """Body-frame rigid motion, mass-normalized elastic state and wheel state."""

    quaternion_xyzw: np.ndarray
    angular_rate: np.ndarray
    modal_position: np.ndarray
    modal_velocity: np.ndarray
    wheel_momentum: np.ndarray
    wheel_energy: float


def sample_sofa_state(model, bus_position, bus_velocity, node_position, node_velocity,
                      wheel_momentum, wheel_energy):
    """Project full SOFA measurements, removing the measured bus rigid motion."""
    attitude = Rotation.from_quat(bus_position[3:])
    radius = node_position - bus_position[:3]
    displacement = attitude.inv().apply(radius) - model["rest_points_m"]
    relative_rate = attitude.inv().apply(
        node_velocity - bus_velocity[:3] - np.cross(bus_velocity[3:], radius))
    bus_modes = model["bus_modes"]
    rotations = np.cross(bus_modes[3:].T[:, None, :], model["rest_points_m"][None, :, :])
    basis = model["nodal_modes"] - bus_modes[:3][None, :, :] - rotations.transpose(1, 2, 0)
    weights = np.repeat(np.sqrt(model["nodal_mass_kg"]), 3)
    basis = basis.reshape(len(weights), -1) * weights[:, None]
    samples = np.column_stack((displacement.ravel(), relative_rate.ravel()))
    position, velocity = np.linalg.lstsq(basis, samples * weights[:, None], rcond=None)[0].T
    deviation = Rotation.from_rotvec(bus_modes[3:] @ position)
    rigid_attitude = attitude * deviation.inv()
    return PlanningState(rigid_attitude.as_quat(),
                         attitude.inv().apply(bus_velocity[3:]) - bus_modes[3:] @ velocity,
                         position, velocity, wheel_momentum, wheel_energy)


def elastic_discretization(model, dt, strain_scale):
    omega = 2 * np.pi * model["frequency_hz"]
    count = len(omega)
    position_scale = strain_scale / model["strain_per_amplitude"]
    coupling = model["bus_modes"][3:].T
    augmented = np.zeros((2 * count + 3, 2 * count + 3))
    augmented[:count, count:2*count] = np.diag(omega)
    augmented[count:2*count, :count] = -np.diag(omega)
    augmented[count:2*count, count:2*count] = -np.diag(model["modal_damping_per_s"])
    augmented[count:2*count, -3:] = coupling / (omega * position_scale)[:, None]
    dynamics = expm(augmented * dt)
    return dynamics[:-3, :-3], dynamics[:-3, -3:], position_scale, omega


def quaternion_product(left, right):
    return ca.vertcat(
        left[3] * right[:3] + right[3] * left[:3] + ca.cross(left[:3], right[:3]),
        left[3] * right[3] - ca.dot(left[:3], right[:3]),
    )


class SlewPrediction:
    """Shared three-axis prediction dynamics and wheel constraints."""

    def __init__(self, opti, model, limits, steps, strain_scale):
        dt = limits.control_dt_s
        count = len(model["frequency_hz"])
        a, b, self.modal_scale, self.modal_omega = elastic_discretization(model, dt, strain_scale)
        self.momentum_limit = limits.momentum_limit_nms
        rigid_inverse = model["rigid_inverse_inertia"]
        rigid_inertia = np.linalg.inv(rigid_inverse)
        self.flex_angle = model["bus_modes"][3:] * self.modal_scale
        flex_rate = self.flex_angle * self.modal_omega
        self.q = q = opti.variable(4, steps + 1)
        self.rate = rate = opti.variable(3, steps + 1)
        self.elastic = elastic = opti.variable(2 * count, steps + 1)
        self.command = command = opti.variable(3, steps)
        self.momentum = momentum = opti.variable(3, steps + 1)
        self.motor = limits.torque_limit_nm * command
        self.bus_rates = rate + flex_rate @ elastic[count:, :]
        self.variables = (q, rate, elastic, momentum, command)
        self.initial = opti.parameter(10 + 2 * count)
        opti.subject_to(ca.vertcat(q[:, 0], rate[:, 0], elastic[:, 0], momentum[:, 0]) ==
                        self.initial)
        opti.subject_to(momentum[:, 1:] == momentum[:, :-1] +
                        (dt * limits.torque_limit_nm / self.momentum_limit) * command)
        opti.subject_to(opti.bounded(-1, ca.vec(command), 1))
        opti.subject_to(opti.bounded(-1, ca.vec(momentum), 1))

        quaternions = []
        for k in range(steps + 1):
            if k < steps:
                rate_mid = (rate[:, k] + rate[:, k+1]) / 2
                q_mid = (q[:, k] + q[:, k+1]) / 2
                bus_rate_mid = (self.bus_rates[:, k] + self.bus_rates[:, k+1]) / 2
                wheel_momentum_mid = (self.momentum_limit / 2) * (momentum[:, k] + momentum[:, k+1])
                bus_torque = -self.motor[:, k] - ca.cross(bus_rate_mid, wheel_momentum_mid)
                opti.subject_to(rate[:, k+1] - rate[:, k] == dt * rigid_inverse @ (
                    bus_torque - ca.cross(rate_mid, rigid_inertia @ rate_mid)))
                opti.subject_to(q[:, k+1] - q[:, k] == dt/2 * quaternion_product(
                    q_mid, ca.vertcat(rate_mid, 0)))
                opti.subject_to(elastic[:, k+1] == a @ elastic[:, k] + b @ bus_torque)
            elastic_q = ca.vertcat(self.flex_angle @ elastic[:count, k] / 2, 1)
            quaternions.append(quaternion_product(q[:, k], elastic_q / ca.norm_2(elastic_q)))
        self.bus_attitude = ca.horzcat(*quaternions)

    def pack(self, state):
        return np.r_[state.quaternion_xyzw, state.angular_rate,
                     state.modal_position / self.modal_scale,
                     state.modal_velocity / (self.modal_scale * self.modal_omega),
                     state.wheel_momentum / self.momentum_limit]


@dataclass(frozen=True)
class SlewStep:
    motor_torque: np.ndarray
    bus_quaternion_xyzw: np.ndarray
    bus_angular_rate: np.ndarray
    modal_position: np.ndarray
    modal_velocity: np.ndarray
    wheel_momentum: np.ndarray


class SlewMPC:
    """Replan to a fixed attitude with wheel limits and a soft terminal cost."""

    def __init__(self, model, settings):
        self.opti = opti = ca.Opti()
        self.prediction = prediction = SlewPrediction(
            opti, model, settings, settings.horizon_steps, strain_scale=2e-4)
        self.target = Rotation.from_euler("xyz", settings.target_rpy_deg, degrees=True)
        self.target_q = opti.parameter(4)
        error = prediction.bus_attitude - ca.repmat(self.target_q, 1, settings.horizon_steps + 1)
        rate = prediction.bus_rates
        opti.minimize(ca.sumsqr(error) + SLEW_RATE_WEIGHT * ca.sumsqr(rate)
                      + SLEW_INPUT_WEIGHT * ca.sumsqr(prediction.command)
                      + 8 * ca.sumsqr(error[:, -1]) + 3 * ca.sumsqr(rate[:, -1]))
        opti.solver("ipopt", {"expand": True, "print_time": False},
                    {"print_level": 0, "sb": "yes", "tol": 1e-8, "max_iter": 150})
        self.has_solution = False

    def solve(self, measured):
        """Return the first torque and predicted state after applying it."""
        target = self.target.as_quat()
        if np.dot(target, measured.quaternion_xyzw) < 0:
            target = -target
        self.opti.set_value(self.target_q, target)
        self.opti.set_value(self.prediction.initial, self.prediction.pack(measured))
        if not self.has_solution:
            self.opti.set_initial(self.prediction.q, ca.repmat(
                ca.DM(measured.quaternion_xyzw), 1, self.prediction.q.size2()))
        solution = self.opti.solve()
        for variable in self.prediction.variables:
            values = solution.value(variable)
            if values.ndim == 1:
                values = values[:, None]
            self.opti.set_initial(variable, np.c_[values[:, 1:], values[:, -1]])
        self.has_solution = True
        prediction = self.prediction
        count = len(prediction.modal_scale)
        elastic = np.asarray(solution.value(prediction.elastic[:, 1]))
        return SlewStep(
            motor_torque=np.asarray(solution.value(prediction.motor[:, 0])),
            bus_quaternion_xyzw=np.asarray(solution.value(prediction.bus_attitude[:, 1])),
            bus_angular_rate=np.asarray(solution.value(prediction.bus_rates[:, 1])),
            modal_position=elastic[:count] * prediction.modal_scale,
            modal_velocity=elastic[count:] * prediction.modal_scale * prediction.modal_omega,
            wheel_momentum=np.asarray(solution.value(prediction.momentum[:, 1])) *
            prediction.momentum_limit,
        )


def solve_plan(model, case, limits, initial=None):
    """Solve the nominal fixed schedule through the requested acquisition and dwell."""
    dt = limits.control_dt_s
    if min(dt, case.physics_dt_s, limits.torque_limit_nm, limits.momentum_limit_nms,
           limits.energy_limit_j, limits.strain_limit) <= 0:
        raise ValueError("Time steps and limits must be positive")
    end = round(limits.acquisition_s + case.dwell_s, 12)
    if not case.link_open_s <= limits.acquisition_s < end <= case.link_close_s:
        raise ValueError("The scheduled dwell must fit inside the link window")
    ratio = np.array([limits.acquisition_s / dt, end / dt, dt / case.physics_dt_s])
    if not np.allclose(ratio, np.round(ratio), atol=1e-9, rtol=0) or ratio[-1] < 1:
        raise ValueError("Align dwell to the control grid and controls to SOFA steps")
    acquisition_node, steps = np.round(ratio[:2]).astype(int)
    time = np.round(np.arange(steps + 1) * dt, 12)
    available = np.array([case.available_wheel_power(t + dt / 2) for t in time[:-1]])

    settings = json.loads(str(model["spacecraft_settings"]))
    wheel_inertia = settings["wheel_inertia_kg_m2"]
    idle = settings["wheel_idle_power_w"]
    efficiency = settings["wheel_motor_efficiency"]
    mode_count = len(model["frequency_hz"])
    target = Rotation.from_euler("xyz", limits.target_rpy_deg, degrees=True)
    if initial is None:
        initial = PlanningState(np.array([0, 0, 0, 1]), np.zeros(3), np.zeros(mode_count),
                                np.zeros(mode_count), np.zeros(3), 0.0)
    reference = Slerp([0, 1], Rotation.from_quat([initial.quaternion_xyzw, target.as_quat()]))
    fraction = np.minimum(time / case.slew_duration_s, 1)
    progress = fraction**3 * (10 - 15*fraction + 6*fraction**2)
    reference_q = reference(progress).as_quat()
    target_q = ca.DM(reference_q[-1])
    tolerance = np.radians(case.pointing_tolerance_deg)

    opti = ca.Opti()
    prediction = SlewPrediction(opti, model, limits, steps, limits.strain_limit)
    q, _, elastic, momentum, command = prediction.variables
    opti.set_value(prediction.initial, prediction.pack(initial))
    power = opti.variable(3, steps)
    abs_mode = opti.variable(mode_count, steps + 1)

    motor = prediction.motor
    speed = (limits.momentum_limit_nms / wheel_inertia) * momentum
    opti.subject_to(ca.vec(power) >= idle)
    opti.subject_to(ca.vec(power) >= ca.vec(idle + motor * speed[:, :-1] / efficiency))
    opti.subject_to(ca.vec(power) >= ca.vec(idle + motor * speed[:, 1:] / efficiency))
    opti.subject_to(ca.sum1(power) <= ca.DM(available).T)
    opti.subject_to(initial.wheel_energy + dt * ca.sum1(ca.sum2(power)) <= limits.energy_limit_j)
    opti.subject_to(ca.vec(abs_mode) >= ca.vec(elastic[:mode_count, :]))
    opti.subject_to(ca.vec(abs_mode) >= -ca.vec(elastic[:mode_count, :]))
    opti.subject_to(ca.sum1(abs_mode) <= 1)

    attitude_errors = prediction.bus_attitude - ca.DM(reference_q.T)
    bus_rates = prediction.bus_rates
    for k in range(acquisition_node, steps + 1):
        # Unit-quaternion chord radius for the full attitude, including roll.
        opti.subject_to(ca.sumsqr((prediction.bus_attitude[:, k] - target_q) /
                                  (2 * np.sin(tolerance / 4))) <= 1)

    objective = (ca.sumsqr(attitude_errors) + 0.005 * ca.sumsqr(bus_rates)
                 + 1e-4 * ca.sumsqr(command) + 1e-3 * ca.sum2(ca.sum1(power))
                 + 10 * ca.sumsqr(attitude_errors[:, -1]) + 10 * ca.sumsqr(bus_rates[:, -1]))
    opti.minimize(objective)
    opti.set_initial(q, reference_q.T)
    opti.set_initial(power, idle)
    opti.solver("ipopt", {"expand": True, "print_time": False},
                {"print_level": 0, "sb": "yes", "tol": 1e-8, "max_iter": 650})
    solution = opti.solve()
    motor_value = np.asarray(solution.value(motor)).T
    momentum_value = limits.momentum_limit_nms * np.asarray(solution.value(momentum)).T
    peak_power = idle + np.maximum(np.maximum(
        motor_value * momentum_value[:-1], motor_value * momentum_value[1:]), 0) / (
            wheel_inertia * efficiency)
    rigid_q = np.asarray(solution.value(q)).T
    elastic_value = np.asarray(solution.value(elastic))
    flex_rotation = Rotation.from_rotvec((prediction.flex_angle @ elastic_value[:mode_count]).T)
    predicted_attitude = Rotation.from_quat(rigid_q) * flex_rotation
    return {
        "time_s": time,
        "wheel_torque_nm": motor_value,
        "wheel_momentum_nms": momentum_value,
        "predicted_peak_power_w": peak_power.sum(axis=1),
        "energy_upper_bound_j": initial.wheel_energy + np.r_[0, np.cumsum(peak_power.sum(axis=1) * dt)],
        "attitude_error_deg": np.degrees((target.inv() * predicted_attitude).magnitude()),
        "bus_quaternion_xyzw": predicted_attitude.as_quat(),
        "strain_upper_bound": limits.strain_limit * np.abs(elastic_value[:mode_count]).sum(axis=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--limits", type=Path, default=DEFAULT_LIMITS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case_data = json.loads(args.case.read_text())
    limits_data = json.loads(args.limits.read_text())
    case = FixedTarget(**case_data)
    limits = ControlLimits(**limits_data)
    with np.load(args.model, allow_pickle=False) as model:
        plan = solve_plan(model, case, limits)
        metadata = {
            "model_version": str(model["model_version"]),
            "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
            "mesh_sha256": str(model["mesh_sha256"]),
            "spacecraft": json.loads(str(model["spacecraft_settings"])),
            "case": case_data,
            "limits": limits_data,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **plan, metadata=json.dumps(metadata, sort_keys=True))
    dwell = plan["time_s"] >= limits.acquisition_s
    print(f"Saved {args.output}")
    print(f"Maximum predicted dwell attitude error: {plan['attitude_error_deg'][dwell].max():.6f} deg")
    print(f"Peak predicted strain bound: {plan['strain_upper_bound'].max():.3e}")
    print(f"Predicted energy bound through dwell: {plan['energy_upper_bound_j'][-1]:.3f} J")


if __name__ == "__main__":
    main()

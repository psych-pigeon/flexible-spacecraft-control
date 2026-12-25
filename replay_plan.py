"""Replay the nominal three-axis motor torque schedule on the full SOFA plant."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import Sofa.Core
import Sofa.Simulation

from mpc import DEFAULT_MODEL, sample_sofa_state
from run_study import angle_error, edge_matrices, peak_strain
from scenario import FixedTarget
from scene import ROOT, build_scene


def summarize(output):
    metadata = json.loads((output / "config_used.json").read_text())
    case = FixedTarget(**metadata["case"])
    limits = metadata["limits"]
    with (output / "telemetry.csv").open() as file:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    with (output / "prediction_comparison.csv").open() as file:
        comparisons = list(csv.DictReader(file))
    end = limits["acquisition_s"] + case.dwell_s
    if not rows or not np.isclose(rows[-1]["time_s"], end, atol=1e-10, rtol=0):
        raise ValueError("The replay did not reach the end of dwell")
    dwell = [row for row in rows if row["time_s"] >= limits["acquisition_s"]]
    max_attitude = max(row["attitude_error_deg"] for row in dwell)
    max_strain = max(row["peak_principal_strain"] for row in rows)
    max_torque = max(abs(row[f"motor_torque_{axis}_nm"]) for row in rows for axis in "xyz")
    max_momentum = max(abs(row[f"wheel_momentum_{axis}_nms"]) for row in rows for axis in "xyz")
    energy = rows[-1]["energy_j"]
    summary = {
        "max_dwell_pointing_error_deg": max(row["pointing_error_deg"] for row in dwell),
        "max_dwell_attitude_error_deg": max_attitude,
        "dwell_attitude_within_tolerance": max_attitude <= case.pointing_tolerance_deg,
        "peak_principal_strain": max_strain,
        "strain_within_limit": max_strain <= limits["strain_limit"],
        "max_sampled_strain_underprediction": max(0.0, max(
            float(row["actual_strain"]) - float(row["predicted_strain_bound"]) for row in comparisons)),
        "peak_sampled_power_w": max(row["power_w"] for row in rows),
        "min_sampled_power_margin_w": min(
            case.available_wheel_power(row["time_s"] - case.physics_dt_s / 2) - row["power_w"]
            for row in rows[1:]),
        "energy_through_dwell_j": energy,
        "energy_within_limit": energy <= limits["energy_limit_j"],
        "peak_wheel_torque_nm": max_torque,
        "torque_within_limit": max_torque <= limits["torque_limit_nm"],
        "peak_wheel_momentum_nms": max_momentum,
        "momentum_within_limit": max_momentum <= limits["momentum_limit_nms"],
        "max_angular_momentum_drift_nms": max(row["angular_momentum_drift_nms"] for row in rows),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def replay(model, plan, metadata, output):
    settings = metadata["spacecraft"]
    limits = metadata["limits"]
    case = FixedTarget(**metadata["case"])
    time_grid = plan["time_s"]
    steps_per_action = round(limits["control_dt_s"] / case.physics_dt_s)
    dt = case.physics_dt_s
    torque_commands = plan["wheel_torque_nm"]
    target = Rotation.from_euler("xyz", limits["target_rpy_deg"], degrees=True)
    boresight = np.array(settings["boresight_body"])
    target_boresight = target.apply(boresight)
    wheel_inertia = settings["wheel_inertia_kg_m2"]
    idle = settings["wheel_idle_power_w"]
    efficiency = settings["wheel_motor_efficiency"]
    mesh_digest = hashlib.sha256((ROOT / settings["appendage_mesh"]).read_bytes()).hexdigest()
    if mesh_digest != metadata["mesh_sha256"]:
        raise ValueError("Replay mesh does not match the mesh used to build the plan")
    if torque_commands.shape != (len(time_grid) - 1, 3) or steps_per_action < 1:
        raise ValueError("Invalid three-axis plan dimensions")

    output.mkdir(parents=True, exist_ok=False)
    (output / "config_used.json").write_text(json.dumps(metadata, indent=2) + "\n")
    root = Sofa.Core.Node("root")
    try:
        bus, wrench, appendage, tetrahedra = build_scene(root, settings, dt)
        Sofa.Simulation.init(root)
        rest = appendage.position.value.copy()
        np.testing.assert_allclose(rest, model["rest_points_m"])
        inverse_rest = np.linalg.inv(edge_matrices(rest, tetrahedra))
        nodal_mass = model["nodal_mass_kg"]
        bus_mass = settings["bus_mass_kg"]
        bus_inertia = bus_mass * np.diag(settings["bus_inertia_per_mass_m2"])
        momentum = np.zeros(3)
        torque = np.zeros(3)
        energy = 0.0
        power = 3 * idle
        first_total_momentum = None
        steps = len(torque_commands) * steps_per_action
        with (output / "telemetry.csv").open("w", newline="", buffering=1) as telemetry, (
                output / "prediction_comparison.csv").open("w", newline="") as comparison:
            writer = csv.writer(telemetry)
            writer.writerow(["time_s", "qx", "qy", "qz", "qw", "pointing_error_deg",
                             "attitude_error_deg", "peak_principal_strain", "power_w", "energy_j",
                             "motor_torque_x_nm", "motor_torque_y_nm", "motor_torque_z_nm",
                             "wheel_momentum_x_nms", "wheel_momentum_y_nms", "wheel_momentum_z_nms",
                             "angular_momentum_drift_nms"])
            compare = csv.writer(comparison)
            compare.writerow(["time_s", "predicted_attitude_error_deg", "actual_attitude_error_deg",
                              "predicted_strain_bound", "actual_strain", "modal_amplitude_norm",
                              "modal_velocity_norm"])
            for step in range(steps + 1):
                time = round(step * dt, 12)
                bus_pose = bus.position.value[0]
                velocity = bus.velocity.value[0]
                xyz = appendage.position.value
                xyz_velocity = appendage.velocity.value
                attitude = Rotation.from_quat(bus_pose[3:])
                error = angle_error(attitude.apply(boresight), target_boresight)
                attitude_error = np.degrees((target.inv() * attitude).magnitude())
                strain = peak_strain(xyz, tetrahedra, inverse_rest)
                if not np.isfinite([error, attitude_error, strain, power, energy]).all():
                    raise RuntimeError(f"Nonfinite SOFA state at {time:g} s")

                # Angular momentum about the inertial origin, including the wheels.
                inertial_rates = attitude.inv().apply(velocity[3:])
                full_momentum = (attitude.apply(bus_inertia @ inertial_rates + momentum)
                                 + bus_mass * np.cross(bus_pose[:3], velocity[:3])
                                 + np.sum(nodal_mass[:, None] * np.cross(xyz, xyz_velocity), axis=0))
                if first_total_momentum is None:
                    first_total_momentum = full_momentum
                drift = np.linalg.norm(full_momentum - first_total_momentum)
                writer.writerow([time, *bus_pose[3:], error, attitude_error, strain, power, energy,
                                 *torque, *momentum, drift])

                control_step = step // steps_per_action
                if step % steps_per_action == 0:
                    measured = sample_sofa_state(model, bus_pose, velocity, xyz, xyz_velocity,
                                                 momentum, energy)
                    predicted = plan["strain_upper_bound"][control_step]
                    compare.writerow([time, plan["attitude_error_deg"][control_step], attitude_error,
                                      predicted, strain, np.linalg.norm(measured.modal_position),
                                      np.linalg.norm(measured.modal_velocity)])
                if step == steps:
                    break

                torque = torque_commands[control_step]
                midpoint = momentum + torque * (dt / 2)
                power = 3 * idle + np.maximum(torque * midpoint / wheel_inertia, 0).sum() / efficiency
                energy += power * dt
                bus_torque = -attitude.apply(torque) - np.cross(velocity[3:], attitude.apply(momentum))
                wrench.forces.value = [[0, 0, 0, *bus_torque]]
                Sofa.Simulation.animate(root, dt)
                momentum += torque * dt

        print(json.dumps(summarize(output), indent=2))
    finally:
        Sofa.Simulation.unload(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.plan, allow_pickle=False) as plan:
        metadata = json.loads(str(plan["metadata"]))
        if hashlib.sha256(args.model.read_bytes()).hexdigest() != metadata["model_sha256"]:
            raise ValueError("Plan was generated with a different reduced model")
        with np.load(args.model, allow_pickle=False) as model:
            replay(model, plan, metadata, args.output)


if __name__ == "__main__":
    main()

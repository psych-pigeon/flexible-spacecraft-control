"""Run the first fixed-target handover and log SOFA measurements."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from math import atan2, degrees, isclose
from pathlib import Path

import numpy as np
import Sofa.Core
import Sofa.Simulation

from scenario import FixedTarget
from scene import DEFAULT_CASE, ROOT, SPACECRAFT, SlewController, build_scene, rotation


FIELDS = [
    "time_s", "qx", "qy", "qz", "qw", "omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s",
    "pointing_error_deg", "roll_error_deg", "peak_abs_principal_strain",
    "wheel_z_torque_nm", "wheel_z_momentum_nms", "wheel_z_speed_rad_s",
    "wheel_power_w", "available_wheel_power_w", "energy_j", "in_link_window",
    "within_pointing_tolerance", "continuous_dwell_s",
]


def edge_matrices(points, tetrahedra):
    vertices = points[tetrahedra]
    return (vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1)


def peak_strain(points, tetrahedra, inverse_rest):
    deformation = edge_matrices(points, tetrahedra) @ inverse_rest
    green_lagrange = 0.5 * (deformation.transpose(0, 2, 1) @ deformation - np.eye(3))
    return float(np.abs(np.linalg.eigvalsh(green_lagrange)).max())


def angle_error(vector, target):
    return degrees(atan2(np.linalg.norm(np.cross(vector, target)), np.dot(vector, target)))


def check_rigid(settings):
    inertia = settings["bus_mass_kg"] * np.diag(settings["bus_inertia_per_mass_m2"])
    torque = np.array([0.002, -0.003, 0.004])
    dt = 0.001
    checks = [(0, 0, 0, 1), (0, np.sin(0.37), 0, np.cos(0.37))]
    for quaternion in checks:
        root = Sofa.Core.Node("root")
        bus, wrench, _, _ = build_scene(root, settings, dt, quaternion, flexible=False)
        try:
            Sofa.Simulation.init(root)
            wrench.forces.value = [[0, 0, 0, *torque]]
            Sofa.Simulation.animate(root, dt)
            attitude = rotation(quaternion)
            expected = np.linalg.solve(attitude @ inertia @ attitude.T, torque)
            velocity = bus.velocity.value[0]
            np.testing.assert_allclose(velocity[:3], 0, atol=1e-12)
            np.testing.assert_allclose(velocity[3:] / dt, expected, rtol=1e-8)
            print(f"Rigid torque check passed. Angular acceleration in world rad/s² = {expected}")
        finally:
            Sofa.Simulation.unload(root)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(settings, case_data, output):
    case = FixedTarget(**case_data)
    dt = case.physics_dt_s
    if not (dt > 0 and 0 < case.slew_duration_s <= case.link_close_s
            and 0 <= case.link_open_s < case.link_close_s
            and 0 < case.dwell_s <= case.link_close_s - case.link_open_s
            and all(isclose(round(t / dt) * dt, t, abs_tol=1e-10)
                    for t in (case.link_open_s, case.link_close_s))):
        raise ValueError("Use positive durations and align link boundaries to the physics time grid")
    count = round(case.link_close_s / dt)

    output.mkdir(parents=True, exist_ok=False)
    mesh_hashes = {
        settings[key]: hashlib.sha256((ROOT / settings[key]).read_bytes()).hexdigest()
        for key in ("bus_mesh", "appendage_mesh")
    }
    save_json(output / "config_used.json",
              {"spacecraft": settings, "case": case_data, "mesh_sha256": mesh_hashes})

    root = Sofa.Core.Node("root")
    bus, wrench, appendage, tetrahedra = build_scene(root, settings, dt)
    drive = root.addObject(SlewController(bus, wrench, case, settings))
    try:
        Sofa.Simulation.init(root)
        rest = appendage.position.value.copy()
        inverse_rest = np.linalg.inv(edge_matrices(rest, tetrahedra))
        # Apply a rigid transform to every node and confirm strain is objective.
        rotated = rest @ case.target_rotation.T + [0.1, 0.2, -0.3]
        rigid_strain = peak_strain(rotated, tetrahedra, inverse_rest)
        if rigid_strain > 1e-9:
            raise RuntimeError(f"Rigid transform produced strain {rigid_strain:g}")

        boresight = np.array(settings["boresight_body"])
        roll_ref = np.array(settings["roll_reference_body"])
        target = case.target_rotation @ boresight
        target_roll = case.target_rotation @ roll_ref
        dwell = longest = peak = max_power = 0.0
        acquisition = dwell_end = dwell_energy = candidate = None

        with (output / "telemetry.csv").open("w", newline="", buffering=1) as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            for step in range(count + 1):
                time = round(step * dt, 12)
                quaternion = bus.position.value[0, 3:]
                omega = bus.velocity.value[0, 3:]
                attitude = rotation(quaternion)
                error = angle_error(attitude @ boresight, target)
                roll_error = angle_error(attitude @ roll_ref, target_roll)
                strain = peak_strain(appendage.position.value, tetrahedra, inverse_rest)
                if not np.isfinite([error, roll_error, strain, drive.torque, drive.energy]).all():
                    raise RuntimeError(f"Nonfinite state at {time:g} s")
                peak = max(peak, strain)
                max_power = max(max_power, drive.power)
                in_window = case.in_link_window(time)
                pointing_ok = error <= case.pointing_tolerance_deg
                if in_window and pointing_ok:
                    if candidate is None:
                        candidate = time
                    dwell = time - candidate
                    longest = max(longest, dwell)
                    if acquisition is None and dwell + 1e-10 >= case.dwell_s:
                        acquisition, dwell_end, dwell_energy = candidate, time, drive.energy
                else:
                    candidate, dwell = None, 0.0

                # Torque and power describe the interval ending at this sample.
                available = case.available_wheel_power(time if step == 0 else time - dt / 2)
                writer.writerow([time, *quaternion, *omega, error, roll_error, strain,
                                 drive.torque, drive.momentum, drive.momentum / drive.wheel_inertia,
                                 drive.power, available, drive.energy, int(in_window),
                                 int(pointing_ok), dwell])
                if step == count:
                    break

                Sofa.Simulation.animate(root, dt)

        summary = {
            "link_completed": acquisition is not None,
            "acquisition_s": acquisition,
            "dwell_completed_s": dwell_end,
            "longest_pointing_dwell_s": longest,
            "final_pointing_error_deg": error,
            "peak_abs_principal_strain": peak,
            "rigid_transform_strain_check": rigid_strain,
            "peak_wheel_power_w": max_power,
            "wheel_energy_at_dwell_completion_j": dwell_energy,
            "wheel_energy_at_link_close_j": drive.energy,
            "tetrahedra": len(tetrahedra),
        }
        save_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
    finally:
        Sofa.Simulation.unload(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--spacecraft", type=Path, default=SPACECRAFT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-rigid", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.spacecraft.read_text())
    if args.check_rigid:
        check_rigid(settings)
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output or ROOT / "runs" / f"{stamp}_fixed_target"
    print(f"Writing {output}", flush=True)
    run(settings, json.loads(args.case.read_text()), output)


if __name__ == "__main__":
    main()

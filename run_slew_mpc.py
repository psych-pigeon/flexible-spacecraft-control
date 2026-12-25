"""Run a closed-loop three-axis slew with MPC or LQR using measurements from SOFA."""

import argparse
import csv
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import Sofa.Core
import Sofa.Simulation

from mpc import DEFAULT_MODEL, SlewMPC, sample_sofa_state
from lqr import SlewLQR
from run_study import edge_matrices, peak_strain
from scene import ROOT, build_scene


DEFAULT_CASE = ROOT / "config/cases/slew_mpc.json"


@dataclass(frozen=True)
class Settings:
    target_rpy_deg: tuple[float, float, float]
    duration_s: float
    physics_dt_s: float
    control_dt_s: float
    horizon_steps: int
    torque_limit_nm: float
    momentum_limit_nms: float


def run(model, case, output, model_digest, controller_name="mpc"):
    dt = case.physics_dt_s
    if min(dt, case.control_dt_s, case.duration_s, case.torque_limit_nm,
           case.momentum_limit_nms, case.horizon_steps) <= 0:
        raise ValueError("The time steps, horizon, duration and wheel limits must be positive")
    ratio = np.array([case.control_dt_s / dt, case.duration_s / case.control_dt_s])
    if not np.allclose(ratio, np.round(ratio), atol=1e-9, rtol=0) or min(ratio) < 1:
        raise ValueError("Align control updates with physics steps and duration with control updates")
    steps_per_update, updates = map(int, np.round(ratio))
    settings = json.loads(str(model["spacecraft_settings"]))
    mesh_digest = hashlib.sha256((ROOT / settings["appendage_mesh"]).read_bytes()).hexdigest()
    if mesh_digest != str(model["mesh_sha256"]):
        raise ValueError("The SOFA mesh changed since the reduced model was built")
    controller = {"mpc": SlewMPC, "lqr": SlewLQR}[controller_name](model, case)
    is_mpc = controller_name == "mpc"

    output.mkdir(parents=True, exist_ok=False)
    config = {"controller": controller_name, "case": asdict(case), "spacecraft": settings, "model_version": str(model["model_version"]),
              "model_sha256": model_digest, "mesh_sha256": mesh_digest}
    (output / "config_used.json").write_text(json.dumps(config, indent=2) + "\n")
    root = Sofa.Core.Node("root")
    try:
        bus, wrench, appendage, tetrahedra = build_scene(root, settings, dt)
        Sofa.Simulation.init(root)
        rest = appendage.position.value.copy()
        np.testing.assert_allclose(rest, model["rest_points_m"], rtol=0, atol=1e-12)
        if not np.array_equal(tetrahedra, model["tetrahedra"]):
            raise ValueError("SOFA tetrahedron ordering differs from the reduced model")
        inverse_rest = np.linalg.inv(edge_matrices(rest, tetrahedra))
        momentum = np.zeros(3)
        torque = np.zeros(3)
        energy = peak = peak_torque = peak_momentum = 0.0
        solve_times = []
        total_steps = steps_per_update * updates
        wheel_inertia = settings["wheel_inertia_kg_m2"]
        efficiency = settings["wheel_motor_efficiency"]
        idle_power = 3 * settings["wheel_idle_power_w"]
        power = idle_power
        count = len(model["frequency_hz"])
        state_fields = [
            "qx", "qy", "qz", "qw", *[f"omega_{axis}_rad_s" for axis in "xyz"],
            *[f"mode_{i + 1}_position" for i in range(count)],
            *[f"mode_{i + 1}_velocity" for i in range(count)],
            *[f"momentum_{axis}_nms" for axis in "xyz"],
        ]
        prediction = None
        with (
            (output / "telemetry.csv").open("w", newline="", buffering=1) as telemetry,
            (output / f"{controller_name}_updates.csv").open("w", newline="", buffering=1) as commands,
            ((output / "prediction_comparison.csv").open("w", newline="", buffering=1)
             if is_mpc else nullcontext()) as comparison,
        ):
            writer, command_writer = csv.writer(telemetry), csv.writer(commands)
            if is_mpc:
                comparison_writer = csv.writer(comparison)
                comparison_writer.writerow(["issued_at_s", "time_s",
                                            *[f"{prefix}_{field}" for prefix in ("pred", "sofa")
                                              for field in state_fields]])
            writer.writerow(["time_s", "qx", "qy", "qz", "qw", "attitude_error_deg",
                             "angular_rate_deg_s", "peak_abs_principal_strain", "wheel_power_w",
                             "wheel_energy_j", "wheel_momentum_x_nms", "wheel_momentum_y_nms",
                             "wheel_momentum_z_nms"])
            command_writer.writerow(["time_s", "attitude_error_deg", "solve_time_s",
                                     "motor_torque_x_nm", "motor_torque_y_nm", "motor_torque_z_nm"])
            for step in range(total_steps + 1):
                time = round(step * dt, 12)
                pose = bus.position.value[0]
                velocity = bus.velocity.value[0]
                points = appendage.position.value
                attitude = Rotation.from_quat(pose[3:])
                error = float(np.degrees((controller.target.inv() * attitude).magnitude()))
                rate = float(np.degrees(np.linalg.norm(velocity[3:])))
                strain = peak_strain(points, tetrahedra, inverse_rest)
                if not np.isfinite([error, rate, strain, energy]).all():
                    raise RuntimeError(f"Nonfinite SOFA state at {time:g} s")
                peak = max(peak, strain)
                writer.writerow([time, *pose[3:], error, rate, strain, power, energy, *momentum])
                if step % steps_per_update == 0:
                    measured = sample_sofa_state(model, pose, velocity, points, appendage.velocity.value,
                                                 momentum, energy)
                    if prediction is not None:
                        comparison_writer.writerow([
                            issued_at, time, *prediction.bus_quaternion_xyzw,
                            *prediction.bus_angular_rate, *prediction.modal_position,
                            *prediction.modal_velocity, *prediction.wheel_momentum,
                            *pose[3:], *attitude.inv().apply(velocity[3:]),
                            *measured.modal_position, *measured.modal_velocity, *momentum,
                        ])
                    if step == total_steps:
                        break
                    start = perf_counter()
                    try:
                        if is_mpc:
                            prediction = controller.solve(measured)
                            torque = prediction.motor_torque
                        else:
                            torque = controller.command(measured)
                    except RuntimeError as exc:
                        raise RuntimeError(f"{controller_name.upper()} failed at simulation time {time:g} s: {exc}") from exc
                    elapsed = perf_counter() - start
                    issued_at = time
                    solve_times.append(elapsed)
                    command_writer.writerow([time, error, elapsed, *torque])
                    peak_torque = max(peak_torque, float(np.max(np.abs(torque))))

                midpoint = momentum + torque * dt / 2
                power = idle_power + np.maximum(torque * midpoint / wheel_inertia, 0).sum() / efficiency
                energy += power * dt
                bus_torque = -attitude.apply(torque) - np.cross(velocity[3:], attitude.apply(momentum))
                wrench.forces.value = [[0, 0, 0, *bus_torque]]
                Sofa.Simulation.animate(root, dt)
                momentum += torque * dt
                peak_momentum = max(peak_momentum, float(np.max(np.abs(momentum))))

        summary = {
            "final_attitude_error_deg": error,
            "final_angular_rate_deg_s": rate,
            f"{controller_name}_updates": len(solve_times),
            "median_solve_time_s": float(np.median(solve_times)),
            "max_solve_time_s": max(solve_times),
            "peak_wheel_torque_nm": peak_torque,
            "peak_wheel_momentum_nms": peak_momentum,
            "peak_abs_principal_strain": peak,
            "wheel_energy_j": float(energy),
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return summary
    finally:
        Sofa.Simulation.unload(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--controller", choices=("mpc", "lqr"), default="mpc")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output or ROOT / "runs" / f"{stamp}_slew_{args.controller}"
    print(f"Writing {output}", flush=True)
    settings = Settings(**json.loads(args.case.read_text()))
    with np.load(args.model, allow_pickle=False) as model:
        digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
        result = run(model, settings, output, digest, args.controller)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

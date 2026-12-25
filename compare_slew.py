"""Compare completed LQR and MPC runs of the same SOFA slew."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(run, controller):
    config = json.loads((run / "config_used.json").read_text())
    if config.pop("controller", "mpc") != controller:
        raise ValueError(f"Expected {controller.upper()} results in {run}")
    data = np.genfromtxt(run / "telemetry.csv", names=True, delimiter=",", ndmin=1)
    updates = np.genfromtxt(run / f"{controller}_updates.csv", names=True, delimiter=",", ndmin=1)
    case = config["case"]
    for rows, dt, include_end in ((data, case["physics_dt_s"], 1), (updates, case["control_dt_s"], 0)):
        grid = np.arange(round(case["duration_s"] / dt) + include_end) * dt
        if (len(rows) != len(grid) or not np.allclose(rows["time_s"], grid, atol=1e-9, rtol=0)
                or not all(np.isfinite(rows[key]).all() for key in rows.dtype.names)):
            raise ValueError(f"Incomplete or misaligned data in {run}")
    torque = np.column_stack([updates[f"motor_torque_{axis}_nm"] for axis in "xyz"])
    momentum = np.column_stack([data[f"wheel_momentum_{axis}_nms"] for axis in "xyz"])
    if (np.abs(torque).max() > case["torque_limit_nm"] + 1e-9 or
            np.abs(momentum).max() > case["momentum_limit_nms"] + 1e-9):
        raise ValueError(f"Wheel limit exceeded in {run}")
    outside = np.flatnonzero(data["attitude_error_deg"] > 0.1)
    first = outside[-1] + 1 if len(outside) else 0
    metrics = {
        "pointing_within_0p1_deg_through_end_from_s": float(data["time_s"][first]) if first < len(data) else None,
        "final_attitude_error_deg": float(data["attitude_error_deg"][-1]),
        "final_rate_deg_s": float(data["angular_rate_deg_s"][-1]),
        "wheel_energy_j": float(data["wheel_energy_j"][-1]),
        "peak_wheel_torque_nm": float(np.abs(torque).max()),
        "peak_wheel_momentum_nms": float(np.abs(momentum).max()),
        "peak_strain_microstrain": float(data["peak_abs_principal_strain"].max() * 1e6),
        "median_command_ms": float(1000 * np.median(updates["solve_time_s"])),
        "max_command_ms": float(1000 * updates["solve_time_s"].max()),
    }
    return config, data, np.abs(momentum).max(axis=1), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mpc_run", type=Path)
    parser.add_argument("lqr_run", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Figure path (.pdf or .png)")
    args = parser.parse_args()
    results = {name: read(path, name) for name, path in (("mpc", args.mpc_run), ("lqr", args.lqr_run))}
    if results["mpc"][0] != results["lqr"][0]:
        raise ValueError("The runs use different cases, spacecraft settings, or model hashes")
    fig, axes = plt.subplots(2, 2, figsize=(7, 3.7), sharex=True, layout="constrained")
    for name, (_, data, momentum, metrics) in results.items():
        print(name.upper(), json.dumps(metrics, indent=2))
        time = data["time_s"]
        style = {"label": name.upper(), "color": "#194f75" if name == "mpc" else "#a94722",
                 "ls": "-" if name == "mpc" else "--", "lw": 1.6}
        axes[0, 0].semilogy(time, np.maximum(data["attitude_error_deg"], 1e-8), **style)
        axes[0, 1].plot(time, data["angular_rate_deg_s"], **style)
        axes[1, 0].plot(time, momentum * 1000, **style)
        axes[1, 1].plot(time, data["wheel_energy_j"], **style)
    axes[0, 0].axhline(0.1, color="0.4", ls=":", lw=1)
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_ylabel("Pointing error (deg)")
    axes[0, 1].set_ylabel("Angular speed (deg/s)")
    axes[1, 0].set_ylabel("Max. |momentum|\n(mN m s)")
    axes[1, 1].set_ylabel("Wheel energy (J)")
    for ax in axes[1]:
        ax.set_xlabel("Simulation time (s)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.margins(x=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

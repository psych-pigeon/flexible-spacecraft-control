"""Plot time-aligned one-step MPC predictions and SOFA prediction errors."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


def plot(run, output):
    comparison = run / "prediction_comparison.csv"
    if not comparison.is_file():
        raise ValueError("This run has no prediction data. Run run_slew_mpc.py to record it.")
    config = json.loads((run / "config_used.json").read_text())
    with comparison.open(newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        if not fields or "pred_qw" not in fields or "issued_at_s" not in fields:
            raise ValueError("Expected the prediction comparison from run_slew_mpc.py")
        rows = np.array([[float(row[field]) for field in fields] for row in reader])
    if not rows.size or not np.isfinite(rows).all():
        raise ValueError("The comparison must contain finite one-step predictions")
    columns = {field: i for i, field in enumerate(fields)}
    time = rows[:, columns["time_s"]]
    issued = rows[:, columns["issued_at_s"]]
    if np.any(np.diff(time) <= 0) or not np.allclose(
            time - issued, config["case"]["control_dt_s"], atol=1e-10, rtol=0):
        raise ValueError("Prediction comparison timestamps do not match the control interval")

    def values(prefix, names):
        return rows[:, [columns[f"{prefix}_{name}"] for name in names]]

    names = ["qx", "qy", "qz", "qw"]
    predicted_attitude = Rotation.from_quat(values("pred", names))
    actual_attitude = Rotation.from_quat(values("sofa", names))
    target = Rotation.from_euler("xyz", config["case"]["target_rpy_deg"], degrees=True)
    attitude_error = np.degrees((actual_attitude.inv() * predicted_attitude).magnitude())

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, panels = plt.subplots(3, 2, figsize=(11, 9), sharex=True, layout="constrained")
    ax = panels[0, 0]
    ax.plot(time, np.degrees((target.inv() * actual_attitude).magnitude()),
            label="SOFA", color="#163d60", linewidth=1.8)
    ax.plot(time, np.degrees((target.inv() * predicted_attitude).magnitude()),
            label="MPC", color="#b75c23", linestyle="--")
    ax.set(title="Attitude error to target", ylabel="deg")
    ax.legend(frameon=False)

    panels[0, 1].plot(time, attitude_error, color="#163d60")
    panels[0, 1].set(title="Attitude prediction error", ylabel="deg")

    def differences(panel, names, labels, title, units, scale=1.0):
        error = scale * (values("pred", names) - values("sofa", names))
        for component, label in zip(error.T, labels):
            panel.plot(time, component, label=label)
        panel.axhline(0, color="0.6", linewidth=0.7)
        panel.set(title=title, ylabel=units)
        panel.ticklabel_format(axis="y", scilimits=(-3, 4), useOffset=False)
        panel.legend(frameon=False, ncols=min(3, len(labels)), fontsize=8)
        return error

    rate_error = differences(panels[1, 0], [f"omega_{axis}_rad_s" for axis in "xyz"], "XYZ",
                             "Body angular rate difference", "deg/s", scale=180/np.pi)
    differences(panels[1, 1], [f"momentum_{axis}_nms" for axis in "xyz"], "XYZ",
                "Wheel momentum difference", "N m s")
    for panel, kind, units in [(panels[2, 0], "position", "m √kg"),
                               (panels[2, 1], "velocity", "m √kg/s")]:
        modal_fields = [field.removeprefix("pred_") for field in fields
                        if field.startswith("pred_mode_") and field.endswith(f"_{kind}")]
        differences(panel, modal_fields, [f"Mode {name.split('_')[1]}" for name in modal_fields],
                    f"Projected modal {kind} difference", units)
        panel.set_xlabel("Simulation time (s)")
    for panel in panels.flat:
        panel.grid(axis="y", alpha=0.25)
    fig.suptitle("One-step slew predictions against SOFA", fontsize=15)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")
    print(f"Peak attitude prediction error: {attitude_error.max():.6g} deg")
    print(f"Peak body-rate prediction error norm: {np.linalg.norm(rate_error, axis=1).max():.6g} deg/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Plot path (defaults to prediction_errors.png in the run)")
    args = parser.parse_args()
    try:
        plot(args.run, args.output or args.run / "prediction_errors.png")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

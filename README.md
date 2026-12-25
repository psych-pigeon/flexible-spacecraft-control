# Flexible spacecraft control

The first study slews a free spacecraft 30° about its initial +Z axis toward a fixed relay. The link opens at 8 s and closes at 20 s. The case requires four consecutive seconds within 0.1° of the target, so the latest acquisition is 16 s. The terminal points along body +X and uses +Z as its roll reference.

## Run the study

Verified with SOFA 26.06.00, SofaPython3 24.12.99 from that release bundle, and Python 3.12. The baseline study uses NumPy. Modal extraction and MPC also use SciPy and CasADi with IPOPT.

```bash
export SOFA_ROOT="$HOME/sofa/SOFA_v26.06.00_Linux"
export SOFAPYTHON3_ROOT="$SOFA_ROOT/plugins/SofaPython3"
export PYTHONPATH="$SOFAPYTHON3_ROOT/lib/python3/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$SOFA_ROOT/lib:$SOFAPYTHON3_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

"$HOME/sofa-venv/bin/python" run_study.py --check-rigid
"$HOME/sofa-venv/bin/python" run_study.py
```

The first command applies a known world-frame torque to the bus at two initial attitudes and checks the resulting angular acceleration against the rotated inertia tensor. The second writes `config_used.json`, `telemetry.csv`, and `summary.json` under a timestamped directory in `runs/`. The resolved configuration includes mesh hashes. Use `--case`, `--spacecraft`, or `--output` to select other inputs or a new output directory.

The CSV records attitude, angular rate, pointing and roll-reference angular error, peak absolute principal Green–Lagrange strain, and wheel torque, momentum, power and energy. The torque and power on a row describe the physics interval ending at that row's time. The first row has zero simulated energy. Acquisition and dwell are evaluated from consecutive physics samples, including the window boundaries. The summary records energy both at dwell completion and when the window closes.

To watch the default slew, activate the Python environment and open the scene in SOFA.

```bash
source "$HOME/sofa-venv/bin/activate"
"$SOFA_ROOT/bin/runSofa" -g imgui -l SofaPython3 scene.py
```

Press Play to run the same controller used by the headless study. Reset returns the scene to the start of the slew. The viewer advances in simulation time, so the four-second slew can take longer to watch. Use the headless command above to save CSV telemetry.

## Closed-loop slew MPC

With the SOFA environment above and the dependencies from `requirements.txt`, run:

```bash
"$HOME/sofa-venv/bin/python" run_slew_mpc.py
```

The default case slews to roll 10°, pitch −15°, and yaw 25°. Every 0.1 s of simulated time, it reads the bus pose, angular rate, and all appendage positions and velocities from SOFA. It projects those measurements into the reduced model, solves a fresh two-second MPC horizon, and applies the first three-axis torque command. The objective drives the attitude error and angular rate toward zero. Wheel torque and wheel momentum are constrained. Strain, electrical power, and energy are logged as diagnostics.

The run ends after six simulated seconds. Edit `config/cases/slew_mpc.json` or pass `--case` to change the target, timing, or wheel limits. The timestamped result folder contains `mpc_updates.csv` with the applied torque and solve time at each update, `telemetry.csv` at the physics rate, and `summary.json`.

To plot prediction errors for a new slew run, pass its results folder to the Matplotlib script:

```bash
"$HOME/sofa-venv/bin/python" plot_slew_prediction.py runs/<slew-run-directory>
```

Each row of `prediction_comparison.csv` pairs the MPC prediction issued at time `issued_at_s` with the realized SOFA state at `time_s`, one control interval later. This compares the two states under the same applied torque. The plot uses the shortest angle between the predicted and SOFA quaternions. The other deviations are predicted minus measured, with SOFA angular velocity expressed in the bus frame and the appendage state projected onto the same mass-normalized basis as the MPC. The plot omits power, energy and nonlinear strain because the simple slew MPC treats them as SOFA diagnostics. Older runs must be replayed with the updated script to record the predictions.

### Compare with LQR

Run both controllers on the same case and generate the comparison plot. Choose fresh run directories for each simulation.

```bash
"$HOME/sofa-venv/bin/python" run_slew_mpc.py --controller mpc --output runs/mpc_comparison
"$HOME/sofa-venv/bin/python" run_slew_mpc.py --controller lqr --output runs/lqr_comparison
"$HOME/sofa-venv/bin/python" compare_slew.py runs/mpc_comparison runs/lqr_comparison --output runs/slew_comparison.pdf
```

LQR uses a discrete Riccati gain about the fixed target with the same six elastic modes and local stage-cost weights as MPC. It clips the wheel torque at each update to respect both the torque and next-step momentum limits. The comparison checks that the case and model match and that all recorded commands and momenta satisfy the limits. It reports the first sample within 0.1° through the end of the run, final pointing and rate, energy, peak strain, and command timing. Timing excludes SOFA and state projection. The compiled report includes the matched trajectories and two CAD views of the assembly.

## Three-axis handover planning baseline

Run these commands from the project directory with the SOFA environment above. Install `requirements.txt` in the Python environment if SciPy or CasADi is missing. Output paths must be new.

```bash
"$HOME/sofa-venv/bin/python" rom.py --modes 6 --candidates 48 --output models/modal_rom_three_axis_v2.npz
"$HOME/sofa-venv/bin/python" mpc.py --model models/modal_rom_three_axis_v2.npz --output runs/three_axis_plan.npz
"$HOME/sofa-venv/bin/python" replay_plan.py runs/three_axis_plan.npz --model models/modal_rom_three_axis_v2.npz --output runs/three_axis_replay
```

`rom.py` assembles the linearized stiffness and lumped mass from the SOFA rest mesh with the bus free and the mount DOFs tied to it. It checks the six rigid modes, mass normalization, and eigenpair residuals. Each retained flexible mode contributes a displacement and a rate. With `--candidates`, it ranks modes by their estimated contribution to strain under torque on each of the three axes. The selected modes, frequencies, mesh hash and spacecraft settings are saved with the model. The original mesh and coarse mesh produce materially different spectra. The first six elastic frequencies span 28.72–31.04 Hz on the original export and 66.82–71.07 Hz on the coarse mesh. Both mesh resolution and the SOFA time step need validation before using this model for quantitative vibration prediction.

`config/cases/nominal_mpc.json` sets the fixed target roll, pitch and yaw in degrees using an extrinsic XYZ Euler sequence, the acquisition time and illustrative wheel, energy and strain limits. The plan runs from rest through the scheduled dwell. It uses three reaction wheels, quaternion attitude, exact zero-order hold of the linear elastic modes, a wheel-power model, and a full-attitude tolerance during dwell. The strain constraint bounds the reconstructed linear strain at the planning nodes by summing the modal contributions. It does not bound the omitted modes or the full SOFA strain. `replay_plan.py` applies the three-axis schedule to SOFA, projects full SOFA measurements into the retained modes, and compares the predicted outputs with measurements.

This is the nominal baseline for the attached paper’s robust controller. The paper uses a nonlinear spectral submanifold (SSM) and propagates separate bounds for departure from the manifold and error in the reduced coordinates. The next comparison requires separate excitation and validation runs for an SSM fit and for estimating those bounds. A formal spacecraft guarantee also requires a stabilized error dynamics and a verified terminal condition that respects the dwell deadline.

The first SOFA replay stayed within the 0.1° attitude tolerance during dwell with a maximum error of 0.0173°. Its peak strain was 47.2 microstrain, much larger than the retained-mode prediction. A 0.12 s zero-torque spin check initialized the bus and free nodes with a compatible +Z spin of 0.4 rad/s. Halving the SOFA step from 20 ms to 10, 5 and 2.5 ms reduced peak strain from 97.1 to 24.5, 6.25 and 1.62 microstrain, respectively. The strain trace has substantial time-discretization error and is unsuitable for calibrating a robustness margin at the baseline step size.

## Plant and control assumptions

- The bus STL and appendage exports are in millimetres. The bus has a 100 mm × 100 mm footprint. The bus center of mass and inertia per unit mass come from volume integration over the closed STL, using a homogeneous solid model. The illustrative 2,700 kg/m³ density gives a 3.013 kg bus. Small off-diagonal terms from the tessellation were rounded to zero. The SOFA rigid state is centered at the bus COM.
- The default mesh, `assets/meshes/appendages_coarse.msh`, represents the four 600 mm STEP tubes with 4.75 mm inner and 5 mm outer radii. Each tube has 24 axial segments and 16 circumferential sectors. Each annular cell is split into six tetrahedra. The physical surface group `mount_bus` retains each mounting face. Set `appendage_mesh` to `assets/meshes/appendages.msh` in a copy of the settings to run the original 129,365-tetrahedron Gmsh export. The scene converts its ASCII 4.1 format for SOFA's loader and takes the mount nodes from the original physical group.
- SOFA maps the mount nodes rigidly to the bus and combines them with the free FEM nodes. The corotational FEM acts on the combined mesh and the mapping transmits reaction forces back to the bus. Material and Rayleigh damping values are illustrative. The run checks that the strain calculation gives near-zero strain under a rigid transform. Quantitative strain and mode-frequency estimates still require mesh and time-step convergence checks.
- The headless study uses a prescribed quintic yaw reference with feedforward and PD feedback. A single +Z wheel supplies the slew torque. Power uses an illustrative motor model with idle draw, efficiency loss in motoring, and dissipative braking. The power schedule and wheel metrics are logged for the baseline. Wheel saturation, full constraint enforcement and MPC are later milestones.

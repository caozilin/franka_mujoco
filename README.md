# Franka Panda MuJoCo Teleoperation + RangedIK

MuJoCo-based Panda teleoperation with the official MuJoCo Menagerie model. The model includes a tendon-driven, equality-constrained symmetric gripper.

## Run

```powershell
cd G:\Code\franka_mujoco
uv run python main.py
```

The MuJoCo rendering window shows the simulation. Keep the small `MuJoCo Franka Teleop` window focused for keyboard input.

| Key | Action |
| --- | --- |
| `W/S` | Base X - / + |
| `A/D` | Base Y - / + |
| `I/K` | Base Z + / - |
| `Q/E` | Tool Rx + / - |
| `U/O` | Tool Ry + / - |
| `J/L` | Tool Rz + / - |
| `1` | Release/recover X task constraint |
| `2` | Release/recover Y task constraint |
| `3` | Release/recover Z task constraint |
| `4` | Release/recover tool Rx task constraint |
| `5` | Release/recover tool Ry task constraint |
| `6` | Release/recover tool Rz task constraint |
| `C/V` | Close / open gripper |
| `H` | Official Franka Home joints |
| `Shift` | 2.5x speed |
| `Esc` | Quit |

For a non-rendered physics smoke test:

```powershell
uv run python main.py --no-viewer --no-gui --duration 1
```

## Live controller selection: selective task space and null space

The control panel starts in `RangedIK (PANOC)` mode. Switch it live to
`Traditional DLS` for comparison; there is no controller command-line option.
`1`–`6` toggle the six Cartesian task dimensions. A released dimension is
neither updated by keyboard input nor added to the IK task Jacobian, so it is
available to the null-space policy. Re-enabling a dimension synchronizes its
target to the current pose to avoid a jump.

The global secondary objective is projected through the task null space. It
combines a preference for the official Franka Home posture, a joint-limit
barrier, and a manipulability-gradient term that becomes stronger near a low
minimum singular value. The control panel displays the active/released
dimensions, minimum singular value and null-space speed.

## RangedIK optimisation mode

`RangedIK` is the default live controller. It is a per-instant, bounded,
weighted non-linear optimisation implementation of Wang et al. (ICRA 2023):
exact Cartesian targets use a **Groove** loss; ranges can use **Swamp** or
**Swamp-Groove** losses.  Its pure-Python PANOC backend follows the author's
OpEn 0.7.7 path (dynamic Lipschitz update, C-BFGS L-BFGS and FBE line search).
The default remains the requested pose-only experiment.  To enable the author
branch's full weighted objective—velocity, acceleration, jerk, soft joint
limits, manipulability and self-collision—run:

```powershell
uv run python main.py --ranged-full-objective
```

`1`--`6` keep their prior meaning: a released dimension has no Cartesian pose
task and is therefore free for the optimiser.  The current UI uses exact or
free axes; finite Cartesian tolerances are exposed as task primitives for
presets/experiments.

Press `7` to switch Q/E, U/O and J/L between tool-frame rotation increments
(default) and base-frame rotation increments.

While `Traditional DLS` is selected, the RangedIK objective is still evaluated
once at every 10 Hz DLS waypoint for the five displayed loss bars. This is
display-only: PANOC does not iterate, and editable weights do not alter DLS.

Run the RangedIK numerical checks:

```powershell
.\.venv\Scripts\python.exe -m tests.test_ranged_ik
```

Implementation mapping and scope are in [docs/rangedik_design.md](docs/rangedik_design.md).

## Layout

```text
main.py             entry point only
teleop/config.py    constants and project paths
teleop/model.py     MuJoCo loading, Panda handles and contact/gripper setup
teleop/math3d.py    SO(3) and Cartesian target math
teleop/ik.py        selective DLS task IK and null-space optimization
teleop/ui.py        keyboard and telemetry panel
teleop/app.py       simulation loop and controller integration
ranged_ik/          RangedIK losses, task objective and bounded solver
tests/              loss and Panda optimisation regression checks
```

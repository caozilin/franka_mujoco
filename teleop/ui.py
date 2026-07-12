from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from .config import DOF_LABELS
from .ik import IKDiagnostics


@dataclass(frozen=True)
class InputSnapshot:
    pressed: set[str]
    gripper_closed: bool
    home_requested: bool
    toggled_dofs: tuple[int, ...]
    active_dofs: np.ndarray
    rotation_in_base: bool
    camera_x: float
    camera_z: float
    camera_pitch_deg: float


class KeyboardPanel:
    """Keyboard input panel plus live RangedIK optimisation diagnostics."""

    CONTROL_KEYS = set("wasdikqejuolcvh1234567") | {"bracketleft", "bracketright", "semicolon", "apostrophe", "comma", "period"}
    _CAMERA_STEPS = {
        "bracketleft": ("x", -0.002), "bracketright": ("x", 0.002),
        "semicolon": ("z", -0.002), "apostrophe": ("z", 0.002),
        "comma": ("pitch", -1.0), "period": ("pitch", 1.0),
    }
    PENALTY_TERMS = (
        "Pose tracking",
        "Motion smoothness",
        "Joint limits",
        "Manipulability",
        "Self collision",
    )
    PENALTY_COLORS = ("#5dade2", "#f5b041", "#58d68d", "#bb8fce", "#ec7063")

    def __init__(self) -> None:
        self._pressed: set[str] = set()
        self._toggled_dofs: list[int] = []
        self.active_dofs = np.ones(6, dtype=bool)
        self.running = True
        self.closed = False
        self.home_requested = False
        self.rotation_in_base = False
        self.camera_x = 0.0
        self.camera_z = 0.0
        self.camera_pitch_deg = 0.0
        self._wrist_photo: ImageTk.PhotoImage | None = None

        self.root = tk.Tk()
        self.root.title("Franka Panda RangedIK Teleoperation")
        self.root.geometry("840x1060+30+30")
        self.root.resizable(False, False)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#18202a")
        self.root.columnconfigure(0, weight=1)

        tk.Label(self.root, text="Franka Panda — RangedIK Teleoperation", font=("Segoe UI", 16, "bold"), fg="#85c1e9", bg="#18202a").grid(row=0, column=0, pady=(14, 3))
        tk.Label(self.root, text="Keep this panel focused for keyboard control", font=("Segoe UI", 9), fg="#aab7c4", bg="#18202a").grid(row=1, column=0, pady=(0, 10))

        controls = tk.Frame(self.root, bg="#24313f", padx=14, pady=9)
        controls.grid(row=2, column=0, sticky="ew", padx=18)
        tk.Label(controls, text="Translation   W/S: X -/+    A/D: Y -/+    I/K: Z +/-", font=("Consolas", 10), fg="#e8edf2", bg="#24313f").grid(row=0, column=0, sticky="w", padx=(0, 44))
        tk.Label(controls, text="Tool rotation   Q/E: Rx    U/O: Ry    J/L: Rz", font=("Consolas", 10), fg="#e8edf2", bg="#24313f").grid(row=0, column=1, sticky="w")
        tk.Label(controls, text="1–6: enable/release axes   7: tool/base rotation frame   H: Home   Esc: quit", font=("Consolas", 9), fg="#b7c8d8", bg="#24313f").grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 0))
        tk.Label(controls, text="D435 calibration   [ / ]: X -/+   ; / ': Z -/+   , / .: pitch -/+", font=("Consolas", 9), fg="#b7c8d8", bg="#24313f").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        actions = tk.Frame(self.root, bg="#18202a")
        actions.grid(row=3, column=0, pady=8)
        tk.Button(actions, text="CLOSE  (C)", width=18, command=lambda: self.set_gripper(True)).grid(row=0, column=0, padx=7)
        tk.Button(actions, text="OPEN  (V)", width=18, command=lambda: self.set_gripper(False)).grid(row=0, column=1, padx=7)
        self.status = tk.StringVar()
        tk.Label(actions, textvariable=self.status, font=("Segoe UI", 10, "bold"), fg="#f5b041", bg="#18202a").grid(row=0, column=2, padx=18)

        summary = tk.Frame(self.root, bg="#203042", padx=12, pady=8)
        summary.grid(row=4, column=0, sticky="ew", padx=18)
        self.task_state = tk.StringVar()
        tk.Label(summary, textvariable=self.task_state, font=("Consolas", 10), justify="left", fg="#58d68d", bg="#203042").grid(row=0, column=0, sticky="w")
        self.ik_state = tk.StringVar(value="RangedIK: waiting for simulation")
        tk.Label(summary, textvariable=self.ik_state, font=("Consolas", 10), justify="right", fg="#d7dee7", bg="#203042").grid(row=0, column=1, sticky="e", padx=(70, 0))

        optimisation = tk.Frame(self.root, bg="#18202a")
        optimisation.grid(row=5, column=0, sticky="ew", padx=18, pady=(12, 4))
        tk.Label(optimisation, text="Optimisation penalty composition", font=("Segoe UI", 11, "bold"), fg="#85c1e9", bg="#18202a").pack(anchor="w")
        tk.Label(optimisation, text="Bias-free excess loss above each atomic task's ideal minimum", font=("Segoe UI", 8), fg="#aab7c4", bg="#18202a").pack(anchor="w")
        self.chart = tk.Canvas(optimisation, width=800, height=170, bg="#101820", highlightthickness=0)
        self.chart.pack(pady=(5, 0))
        self._draw_penalty_chart({})

        timing = tk.Frame(self.root, bg="#18202a")
        timing.grid(row=6, column=0, sticky="ew", padx=18, pady=(10, 0))
        self.timing_state = tk.StringVar(value="Optimizer timing: waiting for samples")
        tk.Label(timing, text="Optimizer timing (last 100 solves)", font=("Segoe UI", 11, "bold"), fg="#85c1e9", bg="#18202a").pack(anchor="w")
        tk.Label(timing, textvariable=self.timing_state, font=("Consolas", 9), fg="#d7dee7", bg="#18202a").pack(anchor="w", pady=(2, 3))
        self.timing_chart = tk.Canvas(timing, width=800, height=95, bg="#101820", highlightthickness=0)
        self.timing_chart.pack()
        self._timings: deque[float] = deque(maxlen=100)
        self._draw_timing_chart()

        telemetry = tk.Frame(self.root, bg="#24313f", padx=13, pady=9)
        telemetry.grid(row=7, column=0, sticky="ew", padx=18, pady=(10, 0))
        tk.Label(telemetry, text="Joint angles (deg)", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#24313f").grid(row=0, column=0, sticky="w")
        tk.Label(telemetry, text="libfranka O_T_EE", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#24313f").grid(row=0, column=1, sticky="w", padx=(76, 0))
        self.joints = tk.StringVar(value="Waiting for simulation...")
        self.pose = tk.StringVar(value="Waiting for simulation...")
        tk.Label(telemetry, textvariable=self.joints, font=("Consolas", 9), justify="left", fg="#e8edf2", bg="#24313f").grid(row=1, column=0, sticky="w", pady=(5, 0))
        tk.Label(telemetry, textvariable=self.pose, font=("Consolas", 9), justify="left", fg="#e8edf2", bg="#24313f").grid(row=1, column=1, sticky="w", padx=(76, 0), pady=(5, 0))

        error_frame = tk.Frame(self.root, bg="#18202a")
        error_frame.grid(row=8, column=0, sticky="ew", padx=18, pady=(10, 0))
        tk.Label(error_frame, text="Goal − actual end-effector error (goal frame)", font=("Segoe UI", 11, "bold"), fg="#85c1e9", bg="#18202a").pack(anchor="w")
        self.error_state = tk.StringVar(value="Waiting for simulation...")
        tk.Label(error_frame, textvariable=self.error_state, font=("Consolas", 9), fg="#d7dee7", bg="#18202a").pack(anchor="w", pady=(2, 3))
        self.error_chart = tk.Canvas(error_frame, width=800, height=142, bg="#101820", highlightthickness=0)
        self.error_chart.pack()

        self.root.bind_all("<KeyPress>", self._on_press)
        self.root.bind_all("<KeyRelease>", self._on_release)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._refresh_task_state()
        self.root.focus_force()

        self.wrist = tk.Toplevel(self.root)
        self.wrist.title("Panda wrist camera")
        self.wrist.geometry("500x320+885+30")
        self.wrist.configure(bg="#18202a")
        tk.Label(self.wrist, text="Wrist camera (D435-style 16:9, lateral bracket)", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#18202a").pack(pady=(7, 3))
        self.wrist_image = tk.Label(self.wrist, bg="#101820")
        self.wrist_image.pack(padx=8, pady=(0, 8))

    def wrist_frame(self, rgb: np.ndarray) -> None:
        """Display the RGB MuJoCo render in the separate wrist-camera pane."""
        self._wrist_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.wrist_image.configure(image=self._wrist_photo)

    def _draw_penalty_chart(self, penalties: dict[str, float]) -> None:
        self.chart.delete("all")
        values = tuple(max(0.0, float(penalties.get(name, 0.0))) for name in self.PENALTY_TERMS)
        total = sum(values)
        for row, (name, value, color) in enumerate(zip(self.PENALTY_TERMS, values, self.PENALTY_COLORS, strict=True)):
            percent = 0.0 if total <= 1e-12 else 100.0 * value / total
            y = 10 + row * 31
            self.chart.create_text(8, y + 8, text=name, anchor="w", fill="#e8edf2", font=("Segoe UI", 9))
            self.chart.create_rectangle(170, y, 710, y + 17, fill="#263746", outline="")
            self.chart.create_rectangle(170, y, 170 + 5.4 * percent, y + 17, fill=color, outline="")
            self.chart.create_text(730, y + 8, text=f"{percent:5.1f}%", anchor="w", fill="#e8edf2", font=("Consolas", 9))

    def _draw_timing_chart(self) -> None:
        self.timing_chart.delete("all")
        if not self._timings:
            self.timing_chart.create_text(400, 48, text="Waiting for RangedIK timing samples", fill="#aab7c4", font=("Segoe UI", 10))
            return
        values = np.asarray(self._timings, dtype=float)
        maximum = max(1.0, float(values.max()) * 1.12)
        budget = 100.0  # 10 Hz teleoperation cycle budget
        width, height = 800.0, 95.0
        for ratio, color, label in ((1.0, "#f5b041", "100 ms budget"),):
            y = height - 12.0 - min(ratio * budget / maximum, 1.0) * (height - 28.0)
            self.timing_chart.create_line(42, y, width - 8, y, fill=color, dash=(3, 3))
            self.timing_chart.create_text(45, y - 7, text=label, anchor="w", fill=color, font=("Segoe UI", 7))
        if len(values) > 1:
            xs = np.linspace(42.0, width - 8.0, len(values))
            ys = height - 12.0 - np.minimum(values / maximum, 1.0) * (height - 28.0)
            points = [coordinate for pair in zip(xs, ys, strict=True) for coordinate in pair]
            self.timing_chart.create_line(*points, fill="#5dade2", width=2, smooth=True)
        latest = values[-1]
        self.timing_chart.create_text(width - 8, 8, text=f"scale 0–{maximum:.1f} ms", anchor="ne", fill="#aab7c4", font=("Consolas", 8))
        self.timing_chart.create_text(42, height - 3, text=f"latest {latest:.1f} ms", anchor="sw", fill="#e8edf2", font=("Consolas", 8))

    def _record_timing(self, elapsed_ms: float) -> None:
        self._timings.append(elapsed_ms)
        samples = np.asarray(self._timings, dtype=float)
        mean = float(samples.mean())
        p95 = float(np.percentile(samples, 95))
        maximum = float(samples.max())
        utilisation = 100.0 * mean / 100.0
        self.timing_state.set(f"latest {elapsed_ms:6.1f} ms   mean {mean:6.1f} ms   P95 {p95:6.1f} ms   max {maximum:6.1f} ms   10 Hz budget used {utilisation:5.1f}%")
        self._draw_timing_chart()

    def _draw_goal_error(self, error: np.ndarray) -> None:
        self.error_chart.delete("all")
        labels = ("X", "Y", "Z", "Rx", "Ry", "Rz")
        # Translation and rotation use separate readable display scales.
        scales = (0.05, 0.05, 0.05, np.deg2rad(15.0), np.deg2rad(15.0), np.deg2rad(15.0))
        center = 420.0
        for index, (label, value, scale) in enumerate(zip(labels, error, scales, strict=True)):
            y = 8 + index * 22
            ratio = float(np.clip(value / scale, -1.0, 1.0))
            color = "#58d68d" if ratio >= 0.0 else "#ec7063"
            self.error_chart.create_text(8, y + 7, text=label, anchor="w", fill="#e8edf2", font=("Consolas", 9))
            self.error_chart.create_line(170, y + 8, 670, y + 8, fill="#314454")
            self.error_chart.create_line(center, y + 1, center, y + 15, fill="#aab7c4")
            self.error_chart.create_rectangle(min(center, center + 245 * ratio), y + 2, max(center, center + 245 * ratio), y + 14, fill=color, outline="")
            shown = value * 1000.0 if index < 3 else np.degrees(value)
            unit = "mm" if index < 3 else "deg"
            self.error_chart.create_text(690, y + 7, text=f"{shown:+8.2f} {unit}", anchor="w", fill="#e8edf2", font=("Consolas", 9))

    def _on_press(self, event: tk.Event[tk.Misc]) -> None:
        name = event.keysym.lower()
        if name == "escape":
            self.running = False
            return
        if name not in self.CONTROL_KEYS:
            return
        repeated = name in self._pressed
        self._pressed.add(name)
        if name == "c":
            self.set_gripper(True)
        elif name == "v":
            self.set_gripper(False)
        elif name == "h":
            self.home_requested = True
        elif name == "7" and not repeated:
            self.rotation_in_base = not self.rotation_in_base
            self._refresh_task_state()
        elif name in self._CAMERA_STEPS:
            variable, increment = self._CAMERA_STEPS[name]
            if variable == "x":
                self.camera_x += increment
            elif variable == "z":
                self.camera_z += increment
            else:
                self.camera_pitch_deg += increment
            self._refresh_task_state()
        elif name in "123456" and not repeated:
            index = int(name) - 1
            self.active_dofs[index] = not self.active_dofs[index]
            self._toggled_dofs.append(index)
            self._refresh_task_state()

    def _on_release(self, event: tk.Event[tk.Misc]) -> None:
        self._pressed.discard(event.keysym.lower())

    def _refresh_task_state(self) -> None:
        active = " ".join(label for label, enabled in zip(DOF_LABELS, self.active_dofs, strict=True) if enabled) or "none"
        released = " ".join(label for label, enabled in zip(DOF_LABELS, self.active_dofs, strict=True) if not enabled) or "none"
        frame = "base frame" if self.rotation_in_base else "tool frame"
        self.task_state.set(
            f"Task constrained: {active}\nReleased / unconstrained: {released}\n"
            f"Rotation commands: {frame} (7 toggles)\n"
            f"D435 calib: X {self.camera_x * 1000.0:+.1f} mm   Z {self.camera_z * 1000.0:+.1f} mm   pitch {self.camera_pitch_deg:+.1f} deg"
        )
        state = "CLOSED" if self.closed else "OPEN"
        self.status.set(f"Gripper: {state}    |    1–6 release/recover axes    |    7 rotation frame")

    def set_gripper(self, closed: bool) -> None:
        self.closed = closed
        self._refresh_task_state()

    def snapshot(self) -> InputSnapshot:
        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.running = False
        toggles = tuple(self._toggled_dofs)
        self._toggled_dofs.clear()
        home = self.home_requested
        self.home_requested = False
        return InputSnapshot(set(self._pressed), self.closed, home, toggles, self.active_dofs.copy(), self.rotation_in_base, self.camera_x, self.camera_z, self.camera_pitch_deg)

    def telemetry(self, q_deg: np.ndarray, position: np.ndarray, rpy_deg: np.ndarray, goal_error: np.ndarray, diagnostics: IKDiagnostics | object, home_hold: bool) -> None:
        self.joints.set("  ".join(f"q{i + 1}: {q_deg[i]:+7.2f} deg" for i in range(4)) + "\n" + "  ".join(f"q{i + 5}: {q_deg[i + 4]:+7.2f} deg" for i in range(3)))
        self.pose.set(f"X: {position[0]:+7.4f} m  Y: {position[1]:+7.4f} m  Z: {position[2]:+7.4f} m\n" f"Roll: {rpy_deg[0]:+7.2f} deg  Pitch: {rpy_deg[1]:+7.2f} deg  Yaw: {rpy_deg[2]:+7.2f} deg")
        self.error_state.set("XYZ: mm   Rx/Ry/Rz: deg   green: positive goal direction   red: negative")
        self._draw_goal_error(goal_error)
        if home_hold:
            self.ik_state.set("Home joint hold — press an enabled Cartesian key to resume")
            self._draw_penalty_chart({})
        elif hasattr(diagnostics, "iterations"):
            self.ik_state.set(f"RangedIK  cost={diagnostics.cost:.3f}   iter={diagnostics.iterations:02d}   {diagnostics.elapsed_ms:.1f} ms   sigma_min={diagnostics.sigma_min:.4f}")
            self._draw_penalty_chart(diagnostics.task_penalties)
            self._record_timing(diagnostics.elapsed_ms)
        elif diagnostics.sigma_min is None:
            self.ik_state.set(f"DLS: all Cartesian DOFs released | null speed {diagnostics.nullspace_speed:.3f} rad/s")
            self._draw_penalty_chart({})
        else:
            self.ik_state.set(f"DLS: sigma_min={diagnostics.sigma_min:.4f}   manipulability={diagnostics.manipulability:.4g}   null={diagnostics.nullspace_speed:.3f} rad/s")
            self._draw_penalty_chart({})

    def close(self) -> None:
        self.running = False
        try:
            self.root.destroy()
            self.wrist.destroy()
        except tk.TclError:
            pass

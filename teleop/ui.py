from __future__ import annotations

from dataclasses import dataclass
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from .config import DOF_LABELS
from .ik import IKDiagnostics
from .preset_tasks import BLOCK_TO_PLATE_TASK, PresetTaskExecutor
from .recording import EvaluationSummary
from .scenes import SceneManager
from .window_layout import CAMERAS_WINDOW_TITLE, MAIN_WINDOW_TITLE, apply_saved_layout, load_layout, place_window_right_of


@dataclass(frozen=True)
class InputSnapshot:
    pressed: set[str]
    gripper_closed: bool
    home_requested: bool
    toggled_dofs: tuple[int, ...]
    active_dofs: np.ndarray
    rotation_in_base: bool
    toggle_evaluation: bool
    toggle_trajectory: bool
    play_trajectory: bool
    objective_weights: np.ndarray
    controller_mode: str
    scene_name: str
    preset_task_name: str
    execute_preset_task: bool
    camera_x_offset: float
    camera_z_offset: float
    camera_pitch_offset_deg: float
    main_camera_x_offset: float
    main_camera_z_offset: float
    main_camera_pitch_offset_deg: float
    main_camera_seed: int
    set_tolerance_frame: bool


class KeyboardPanel:
    """Keyboard input panel with live RangedIK and DLS comparison controls."""

    PANEL_WIDTH = 960
    CHART_WIDTH = PANEL_WIDTH - 40
    CAMERA_PANEL_WIDTH = 840

    CONTROL_KEYS = set("wasdikqejuolcvh1234567890") | {
        "bracketleft", "bracketright", "semicolon", "apostrophe", "comma", "period",
    }
    _CAMERA_STEPS = {
        "bracketleft": ("x", -0.002), "bracketright": ("x", 0.002),
        "semicolon": ("z", -0.002), "apostrophe": ("z", 0.002),
        "comma": ("pitch", -1.0), "period": ("pitch", 1.0),
    }
    PENALTY_TERMS = ("Pose tracking", "Motion smoothness", "Joint limits", "Manipulability", "Self collision")
    PENALTY_COLORS = ("#5dade2", "#f5b041", "#58d68d", "#bb8fce", "#ec7063")
    WEIGHT_FIELDS = ((("P", 0), ("R", 1)), (("V", 2), ("A", 3), ("J", 4)), (("W", 5),), (("W", 6),), (("W", 7),))
    CONTROLLER_CHOICES = {
        "RangedIK (PANOC)": "ranged",
        "Traditional DLS": "dls",
        "Op-space impedance": "impedance",
    }
    def __init__(self, initial_weights: np.ndarray, camera_adjust_mode: str = "none") -> None:
        self._pressed: set[str] = set()
        self._toggled_dofs: list[int] = []
        self._toggle_evaluation = self._toggle_trajectory = self._play_trajectory = False
        self._execute_preset_task = False
        self._set_tolerance_frame = False
        self._objective_weights = np.asarray(initial_weights, dtype=float).copy()
        self.active_dofs = np.ones(6, dtype=bool)
        self.running, self.closed, self.home_requested, self.rotation_in_base = True, False, False, False
        self.camera_x_offset = 0.0
        self.camera_z_offset = 0.0
        self.camera_pitch_offset_deg = 0.0
        self.main_camera_x_offset = 0.0
        self.main_camera_z_offset = 0.0
        self.main_camera_pitch_offset_deg = 0.0
        if camera_adjust_mode not in {"none", "main", "wrist"}:
            raise ValueError(f"Unknown camera adjustment mode: {camera_adjust_mode}")
        self.camera_adjust_mode = camera_adjust_mode
        self._wrist_photo: ImageTk.PhotoImage | None = None
        self._side_photo: ImageTk.PhotoImage | None = None

        self.root = tk.Tk()
        self.root.title(MAIN_WINDOW_TITLE)
        self._scene_name = tk.StringVar(master=self.root, value="Blocks")
        self._preset_task_name = tk.StringVar(master=self.root, value=BLOCK_TO_PLATE_TASK)
        self._main_camera_seed = tk.StringVar(master=self.root, value="-1")
        self._main_camera_seed_value = -1
        self.root.geometry(f"{self.PANEL_WIDTH}x1160+10+10")
        self.root.resizable(False, False)
        self.root.configure(bg="#18202a")
        self.root.columnconfigure(0, weight=1)
        tk.Label(self.root, text="Franka Panda — RangedIK Teleoperation", font=("Segoe UI", 16, "bold"), fg="#85c1e9", bg="#18202a").grid(row=0, column=0, pady=(14, 3))
        tk.Label(self.root, text="Keep this panel focused for keyboard control", font=("Segoe UI", 9), fg="#aab7c4", bg="#18202a").grid(row=1, column=0, pady=(0, 10))

        controls = tk.Frame(self.root, bg="#24313f", padx=14, pady=9)
        controls.grid(row=2, column=0, sticky="ew", padx=18)
        tk.Label(controls, text="Translation   W/S: X -/+    A/D: Y -/+    I/K: Z +/-", font=("Consolas", 10), fg="#e8edf2", bg="#24313f").grid(row=0, column=0, sticky="w", padx=(0, 44))
        tk.Label(controls, text="Tool rotation   Q/E: Rx    U/O: Ry    J/L: Rz", font=("Consolas", 10), fg="#e8edf2", bg="#24313f").grid(row=0, column=1, sticky="w")
        tk.Label(controls, text="1–6: enable/release axes   7: tool/base rotation frame   H: Home   Esc: quit", font=("Consolas", 9), fg="#b7c8d8", bg="#24313f").grid(row=1, column=0, sticky="w", pady=(5, 0))
        scene_controls = tk.Frame(controls, bg="#24313f")
        scene_controls.grid(row=1, column=1, sticky="e", pady=(4, 0))
        tk.Label(scene_controls, text="Scene:", font=("Segoe UI", 9), fg="#aab7c4", bg="#24313f").pack(side="left")
        self._scene_selector = ttk.Combobox(scene_controls, textvariable=self._scene_name, values=SceneManager.NAMES, state="readonly", width=13)
        self._scene_selector.pack(side="left", padx=(4, 0))
        self._scene_selector.bind("<<ComboboxSelected>>", self._on_scene_selected)
        tk.Label(scene_controls, text="Main camera seed (-1=off):", font=("Segoe UI", 9), fg="#aab7c4", bg="#24313f").pack(side="left", padx=(14, 4))
        self._main_camera_seed_entry = tk.Entry(scene_controls, textvariable=self._main_camera_seed, width=10, justify="right", font=("Consolas", 9))
        self._main_camera_seed_entry.pack(side="left")
        self._main_camera_seed_entry.bind("<Return>", lambda _event: self.root.focus_force())

        actions = tk.Frame(self.root, bg="#18202a")
        actions.grid(row=3, column=0, pady=8)
        tk.Button(actions, text="CLOSE  (C)", width=18, command=lambda: self.set_gripper(True)).grid(row=0, column=0, padx=7)
        tk.Button(actions, text="OPEN  (V)", width=18, command=lambda: self.set_gripper(False)).grid(row=0, column=1, padx=7)
        self.status = tk.StringVar()
        tk.Label(actions, textvariable=self.status, font=("Segoe UI", 10, "bold"), fg="#f5b041", bg="#18202a").grid(row=0, column=2, padx=18)
        self._controller_mode = tk.StringVar(value="RangedIK (PANOC)")
        controller_row = tk.Frame(actions, bg="#18202a")
        controller_row.grid(row=1, column=0, columnspan=3, sticky="w", pady=(7, 0))
        tk.Label(controller_row, text="Controller:", font=("Segoe UI", 9), fg="#aab7c4", bg="#18202a").pack(side="left", padx=(7, 8))
        self._controller_selector = ttk.Combobox(controller_row, textvariable=self._controller_mode, values=tuple(self.CONTROLLER_CHOICES), state="readonly", width=21)
        self._controller_selector.pack(side="left")
        self._controller_selector.bind("<<ComboboxSelected>>", lambda _event: self.root.focus_force())
        tk.Label(controller_row, text="Task:", font=("Segoe UI", 9), fg="#aab7c4", bg="#18202a").pack(side="left", padx=(22, 6))
        self._preset_task_selector = ttk.Combobox(controller_row, textvariable=self._preset_task_name, values=(BLOCK_TO_PLATE_TASK,), state="readonly", width=19)
        self._preset_task_selector.pack(side="left")
        self._preset_task_button = tk.Button(controller_row, text="EXECUTE", width=8, command=self._request_preset_task)
        self._preset_task_button.pack(side="left", padx=(6, 0))
        self._preset_task_status = tk.StringVar(value="idle")
        tk.Label(controller_row, textvariable=self._preset_task_status, font=("Segoe UI", 8), fg="#58d68d", bg="#18202a").pack(side="left", padx=(7, 0))

        summary = tk.Frame(self.root, bg="#203042", padx=12, pady=8)
        summary.grid(row=4, column=0, sticky="ew", padx=18)
        self.task_state, self.ik_state = tk.StringVar(), tk.StringVar(value="RangedIK: waiting for simulation")
        tk.Label(summary, textvariable=self.task_state, font=("Consolas", 10), justify="left", fg="#58d68d", bg="#203042").grid(row=0, column=0, sticky="w")
        tk.Label(summary, textvariable=self.ik_state, font=("Consolas", 10), justify="right", fg="#d7dee7", bg="#203042").grid(row=0, column=1, sticky="e", padx=(70, 0))
        self.record_state = tk.StringVar(value="Metrics: idle (8)    Trajectory: idle (9 record, 0 replay)")
        tk.Label(summary, textvariable=self.record_state, font=("Consolas", 9), justify="left", fg="#f5b041", bg="#203042").grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 0))

        optimisation = tk.Frame(self.root, bg="#18202a")
        optimisation.grid(row=5, column=0, sticky="ew", padx=18, pady=(12, 4))
        tk.Label(optimisation, text="Optimisation penalty composition", font=("Segoe UI", 11, "bold"), fg="#85c1e9", bg="#18202a").pack(anchor="w")
        tk.Label(optimisation, text="Offset-adjusted excess loss above each atomic task's ideal minimum", font=("Segoe UI", 8), fg="#aab7c4", bg="#18202a").pack(anchor="w")
        self.chart = tk.Canvas(optimisation, width=self.CHART_WIDTH, height=170, bg="#101820", highlightthickness=0)
        self.chart.pack(pady=(5, 0))
        self._weight_vars = [tk.StringVar(value=f"{value:g}") for value in self._objective_weights]
        self._weight_entries = [tk.Entry(self.chart, textvariable=value, width=5, justify="right", font=("Consolas", 8)) for value in self._weight_vars]
        for entry in self._weight_entries:
            entry.bind("<KeyPress>", self._weight_entry_keypress)
            entry.bind("<Return>", lambda _event: self.root.focus_force())
        self._draw_penalty_chart({})

        telemetry = tk.Frame(self.root, bg="#24313f", padx=13, pady=9)
        telemetry.grid(row=6, column=0, sticky="ew", padx=18, pady=(10, 0))
        self.joints, self.pose = tk.StringVar(value="Waiting for simulation..."), tk.StringVar(value="Waiting for simulation...")
        tk.Label(telemetry, text="Joint angles (deg)", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#24313f").grid(row=0, column=0, sticky="w")
        tk.Label(telemetry, textvariable=self.joints, font=("Consolas", 9), justify="left", fg="#e8edf2", bg="#24313f").grid(row=1, column=0, sticky="w", pady=(5, 0))
        tk.Label(telemetry, text="libfranka O_T_EE", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#24313f").grid(row=2, column=0, sticky="w", pady=(7, 0))
        tk.Label(telemetry, textvariable=self.pose, font=("Consolas", 9), justify="left", fg="#e8edf2", bg="#24313f").grid(row=3, column=0, sticky="w", pady=(5, 0))
        tolerance_panel = tk.Frame(telemetry, bg="#24313f")
        tolerance_panel.grid(row=2, column=1, rowspan=2, sticky="e", padx=(34, 0), pady=(7, 0))
        tk.Button(tolerance_panel, text="SET ROT TOL FRAME", width=19, command=self._request_tolerance_frame).pack(anchor="e")
        self.rotation_tolerance_state = tk.StringVar(value="Rotation tolerance: inactive")
        tk.Label(tolerance_panel, textvariable=self.rotation_tolerance_state, font=("Consolas", 9), justify="left", fg="#f5b041", bg="#24313f").pack(anchor="e", pady=(6, 0))

        errors = tk.Frame(self.root, bg="#18202a")
        errors.grid(row=7, column=0, sticky="ew", padx=18, pady=(6, 0))
        tk.Label(errors, text="Goal ↔ actual task error (Base XYZ / rotation task frame)", font=("Segoe UI", 11, "bold"), fg="#85c1e9", bg="#18202a").pack(anchor="w")
        self.error_state = tk.StringVar(value="Waiting for simulation...")
        tk.Label(errors, textvariable=self.error_state, font=("Consolas", 9), fg="#d7dee7", bg="#18202a").pack(anchor="w", pady=(2, 3))
        self.error_chart = tk.Canvas(errors, width=self.CHART_WIDTH, height=104, bg="#101820", highlightthickness=0); self.error_chart.pack()

        evaluation = tk.Frame(self.root, bg="#24313f", padx=13, pady=8)
        evaluation.grid(row=8, column=0, sticky="ew", padx=18, pady=(10, 0))
        tk.Label(evaluation, text="RangedIK evaluation (actual state, 10 Hz)", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#24313f").pack(anchor="w")
        self.evaluation_state = tk.StringVar(value="Press 8 to start measurement")
        tk.Label(evaluation, textvariable=self.evaluation_state, font=("Consolas", 9), justify="left", fg="#e8edf2", bg="#24313f").pack(anchor="w", pady=(4, 0))

        self.root.bind_all("<KeyPress>", self._on_press); self.root.bind_all("<KeyRelease>", self._on_release)
        self.root.protocol("WM_DELETE_WINDOW", self.close); self._refresh_task_state(); self.root.focus_force()
        # Start beside the operation panel; after mapping, the callback below
        # corrects for the native title-bar width and makes the edges flush.
        camera_x = 10 + self.PANEL_WIDTH
        self.wrist = tk.Toplevel(self.root); self.wrist.title(CAMERAS_WINDOW_TITLE); self.wrist.geometry(f"{self.CAMERA_PANEL_WIDTH}x390+{camera_x}+10"); self.wrist.configure(bg="#18202a")
        camera_grid = tk.Frame(self.wrist, bg="#18202a"); camera_grid.pack(padx=8, pady=(7, 8))
        tk.Label(camera_grid, text="Wrist camera (D435 RGB 640x480)", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#18202a").grid(row=0, column=0, pady=(0, 3))
        tk.Label(camera_grid, text="Table side view", font=("Segoe UI", 10, "bold"), fg="#85c1e9", bg="#18202a").grid(row=0, column=1, pady=(0, 0))
        self.wrist_camera_state = tk.StringVar(value="Fixed trim: dX=+22 mm  dZ=-42 mm  pitch=-18 deg   |   live: dX=+0 mm  dZ=+0 mm  dP=+0 deg")
        tk.Label(camera_grid, textvariable=self.wrist_camera_state, font=("Consolas", 8), justify="left", fg="#aab7c4", bg="#18202a").grid(row=1, column=0, pady=(0, 3))
        self.side_camera_state = tk.StringVar(value="Fixed: X=+0.400  Y=+0.910  Z=+0.920 m  P=-2.0 deg")
        tk.Label(camera_grid, textvariable=self.side_camera_state, font=("Consolas", 8), fg="#aab7c4", bg="#18202a").grid(row=1, column=1, pady=(0, 3))
        self.wrist_image = tk.Label(camera_grid, bg="#101820"); self.wrist_image.grid(row=2, column=0, padx=(0, 8))
        self.side_image = tk.Label(camera_grid, bg="#101820"); self.side_image.grid(row=2, column=1)
        self._refresh_camera_state()
        self.root.update_idletasks()
        self.root.after_idle(self._place_initial_windows)

    def _place_initial_windows(self) -> None:
        """Restore a captured layout, or make the camera panel flush to the right."""
        saved_layout = load_layout()
        if "main" in saved_layout or "cameras" in saved_layout:
            apply_saved_layout(self.root.winfo_id(), "main")
            apply_saved_layout(self.wrist.winfo_id(), "cameras")
        else:
            place_window_right_of(self.root.winfo_id(), self.wrist.winfo_id())

    def camera_frames(self, wrist_rgb: np.ndarray, side_rgb: np.ndarray) -> None:
        """Update the wrist and fixed tabletop-side camera previews together."""
        self._wrist_photo = ImageTk.PhotoImage(Image.fromarray(wrist_rgb))
        self._side_photo = ImageTk.PhotoImage(Image.fromarray(side_rgb))
        self.wrist_image.configure(image=self._wrist_photo)
        self.side_image.configure(image=self._side_photo)

    def _draw_penalty_chart(self, penalties: dict[str, float]) -> None:
        self.chart.delete("all"); values = tuple(max(0.0, float(penalties.get(n, 0.0))) for n in self.PENALTY_TERMS); total = sum(values)
        bar_left, bar_right = 310, self.CHART_WIDTH - 240
        bar_width = bar_right - bar_left
        for row, (name, value, color) in enumerate(zip(self.PENALTY_TERMS, values, self.PENALTY_COLORS, strict=True)):
            percent, y = (0.0 if total <= 1e-12 else 100.0 * value / total), 10 + row * 31
            self.chart.create_text(8, y + 8, text=name, anchor="w", fill="#e8edf2", font=("Segoe UI", 9))
            for column, (label, weight_index) in enumerate(self.WEIGHT_FIELDS[row]):
                x = 96 + 56 * column
                self.chart.create_text(x, y + 8, text=label, anchor="w", fill="#aab7c4", font=("Consolas", 8)); self.chart.create_window(x + 30, y + 8, window=self._weight_entries[weight_index])
            self.chart.create_rectangle(bar_left, y, bar_right, y + 17, fill="#263746", outline="")
            self.chart.create_rectangle(bar_left, y, bar_left + bar_width * percent / 100.0, y + 17, fill=color, outline=""); self.chart.create_text(bar_right + 20, y + 8, text=f"{percent:5.1f}%  {value:8.2f}", anchor="w", fill="#e8edf2", font=("Consolas", 9))

    def _draw_goal_error(self, error: np.ndarray) -> None:
        """Draw position and orientation errors as two compact 3-row columns."""
        self.error_chart.delete("all")
        labels = ("X", "Y", "Z", "Rx", "Ry", "Rz")
        scales = (0.05, 0.05, 0.05, *([np.deg2rad(15.0)] * 3))
        column_width = self.CHART_WIDTH / 2.0
        for index, (label, value, scale) in enumerate(zip(labels, error, scales, strict=True)):
            column, row = divmod(index, 3)
            column_left, y = 8 + column * column_width, 4 + row * 33
            bar_left, bar_right = column_left + 30, column_left + column_width - 135
            center = 0.5 * (bar_left + bar_right)
            half_bar = 0.5 * (bar_right - bar_left) - 3
            ratio = float(np.clip(value / scale, -1.0, 1.0))
            color = "#58d68d" if ratio >= 0.0 else "#ec7063"
            self.error_chart.create_text(column_left, y + 8, text=label, anchor="w", fill="#e8edf2", font=("Consolas", 9))
            self.error_chart.create_line(bar_left, y + 8, bar_right, y + 8, fill="#314454")
            self.error_chart.create_line(center, y + 1, center, y + 15, fill="#aab7c4")
            self.error_chart.create_rectangle(min(center, center + half_bar * ratio), y + 2, max(center, center + half_bar * ratio), y + 14, fill=color, outline="")
            shown, unit = (value * 1000.0, "mm") if index < 3 else (np.degrees(value), "deg")
            self.error_chart.create_text(bar_right + 10, y + 8, text=f"{shown:+8.2f} {unit}", anchor="w", fill="#e8edf2", font=("Consolas", 9))

    def _on_press(self, event: tk.Event[tk.Misc]) -> None:
        # Numeric entry widgets own their editing keys; their dedicated
        # handler below returns focus to the teleop panel for motion keys.
        if isinstance(event.widget, tk.Entry):
            return
        name = event.keysym.lower()
        if name == "escape": self.running = False; return
        if name not in self.CONTROL_KEYS: return
        repeated = name in self._pressed; self._pressed.add(name)
        if name == "c": self.set_gripper(True)
        elif name == "v": self.set_gripper(False)
        elif name == "h": self.home_requested = True
        elif name == "7" and not repeated: self.rotation_in_base = not self.rotation_in_base; self._refresh_task_state()
        elif name == "8" and not repeated: self._toggle_evaluation = True
        elif name == "9" and not repeated: self._toggle_trajectory = True
        elif name == "0" and not repeated: self._play_trajectory = True
        elif name in self._CAMERA_STEPS:
            adjust_target = self.camera_adjust_mode
            if adjust_target == "none":
                return
            variable, increment = self._CAMERA_STEPS[name]
            if adjust_target == "wrist":
                if variable == "x": self.camera_x_offset += increment
                elif variable == "z": self.camera_z_offset += increment
                else: self.camera_pitch_offset_deg += increment
            else:
                if variable == "x": self.main_camera_x_offset += increment
                elif variable == "z": self.main_camera_z_offset += increment
                else: self.main_camera_pitch_offset_deg += increment
            self._refresh_camera_state()
        elif name in "123456" and not repeated:
            index = int(name) - 1; self.active_dofs[index] = not self.active_dofs[index]; self._toggled_dofs.append(index); self._refresh_task_state()

    def _weight_entry_keypress(self, event: tk.Event[tk.Misc]) -> str | None:
        """Do not let continuous teleop letters end up in a weight field."""
        name = event.keysym.lower()
        if name not in set("wasdikqejuolcvh"):
            return None
        repeated = name in self._pressed
        self._pressed.add(name)
        if name == "c": self.set_gripper(True)
        elif name == "v": self.set_gripper(False)
        elif name == "h": self.home_requested = True
        self.root.focus_force()
        return "break"

    def _on_release(self, event: tk.Event[tk.Misc]) -> None: self._pressed.discard(event.keysym.lower())
    def _on_scene_selected(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        tasks = PresetTaskExecutor.task_names(self._scene_name.get())
        values = tasks if tasks else ("(no preset task)",)
        self._preset_task_selector.configure(values=values)
        self._preset_task_name.set(values[0])
        self._preset_task_status.set("idle")
        self.root.focus_force()
    def _request_preset_task(self) -> None:
        if self._preset_task_name.get() != "(no preset task)":
            self._execute_preset_task = True
            self._preset_task_status.set("queued")
        self.root.focus_force()
    def _request_tolerance_frame(self) -> None:
        self._set_tolerance_frame = True
        self.root.focus_force()

    def _refresh_camera_state(self) -> None:
        if self.camera_adjust_mode == "main":
            text = (f"Adjust MAIN: dX={self.main_camera_x_offset * 1000.0:+.0f} mm  "
                    f"dZ={self.main_camera_z_offset * 1000.0:+.0f} mm  dP={self.main_camera_pitch_offset_deg:+.0f} deg  |  [ ] ; ' , .")
        elif self.camera_adjust_mode == "wrist":
            text = ("Fixed dX=+22 mm dZ=-42 mm pitch=-18 deg | "
                    f"Adjust WRIST: dX={self.camera_x_offset * 1000.0:+.0f} mm  "
                    f"dZ={self.camera_z_offset * 1000.0:+.0f} mm  dP={self.camera_pitch_offset_deg:+.0f} deg")
        else:
            text = "Fixed dX=+22 mm  dZ=-42 mm  pitch=-18 deg  |  camera adjustment disabled"
        self.wrist_camera_state.set(text)
    def _refresh_task_state(self) -> None:
        active = " ".join(l for l, e in zip(DOF_LABELS, self.active_dofs, strict=True) if e) or "none"; released = " ".join(l for l, e in zip(DOF_LABELS, self.active_dofs, strict=True) if not e) or "none"; frame = "base frame" if self.rotation_in_base else "tool frame"
        self.task_state.set(f"Task constrained: {active}\nReleased / unconstrained: {released}\nRotation commands: {frame} (7 toggles)"); self.status.set(f"Gripper: {'CLOSED' if self.closed else 'OPEN'}    |    1–6 release/recover axes    |    7 rotation frame")
    def set_gripper(self, closed: bool) -> None: self.closed = closed; self._refresh_task_state()
    def snapshot(self) -> InputSnapshot:
        try: self.root.update_idletasks(); self.root.update()
        except tk.TclError: self.running = False
        toggles, self._toggled_dofs = tuple(self._toggled_dofs), []; home, self.home_requested = self.home_requested, False
        evaluation, self._toggle_evaluation = self._toggle_evaluation, False
        trajectory, self._toggle_trajectory = self._toggle_trajectory, False
        playback, self._play_trajectory = self._play_trajectory, False
        execute_preset, self._execute_preset_task = self._execute_preset_task, False
        set_tolerance, self._set_tolerance_frame = self._set_tolerance_frame, False
        for index, variable in enumerate(self._weight_vars):
            try:
                value = float(variable.get())
                if np.isfinite(value): self._objective_weights[index] = np.clip(value, 0.0, 1000.0)
            except ValueError:
                pass
        try:
            seed = int(self._main_camera_seed.get().strip())
            if not -1 <= seed < (1 << 63):
                raise ValueError
            self._main_camera_seed_value = seed
            self._main_camera_seed_entry.configure(bg="#ffffff")
        except ValueError:
            # Keep the last valid pose while the user is editing an incomplete
            # or invalid integer. A valid value takes effect on the next step.
            self._main_camera_seed_entry.configure(bg="#ffd6d6")
        controller_mode = self.CONTROLLER_CHOICES[self._controller_mode.get()]
        return InputSnapshot(set(self._pressed), self.closed, home, toggles, self.active_dofs.copy(), self.rotation_in_base, evaluation, trajectory, playback, self._objective_weights.copy(), controller_mode, self._scene_name.get(), self._preset_task_name.get(), execute_preset, self.camera_x_offset, self.camera_z_offset, self.camera_pitch_offset_deg, self.main_camera_x_offset, self.main_camera_z_offset, self.main_camera_pitch_offset_deg, self._main_camera_seed_value, set_tolerance)

    def preset_task_status(self, status: str) -> None:
        self._preset_task_status.set(status.removeprefix("Preset task: "))

    def recording_state(self, evaluation_recording: bool, trajectory_recording: bool, trajectory_playing: bool, progress: tuple[int, int]) -> None:
        metrics = "RECORDING" if evaluation_recording else "idle"
        trajectory = f"PLAY {progress[0]}/{progress[1]}" if trajectory_playing else (f"RECORDING {progress[1]} steps" if trajectory_recording else "idle")
        self.record_state.set(f"Metrics: {metrics} (8)    Trajectory: {trajectory} (9 record, 0 replay)")

    def evaluation(self, summary: EvaluationSummary, recording: bool) -> None:
        state = "RECORDING" if recording else "LAST RESULT"
        self.evaluation_state.set(
            f"{state}  samples={summary.samples}  tolerance: pos>10 mm or rot>0.10 rad; idle filter <0.002 rad\n"
            f"Mean Pos. Error: {summary.mean_position_error_m:.5f} m    Mean Rot. Error: {summary.mean_rotation_error_rad:.5f} rad\n"
            f"Mean Joint Vel.: {summary.mean_joint_velocity_rad_s:.4f} rad/s    Acc.: {summary.mean_joint_acceleration_rad_s2:.4f} rad/s²    Jerk: {summary.mean_joint_jerk_rad_s3:.4f} rad/s³\n"
            f"Mean Manipulability: {summary.mean_manipulability:.5f}    # Exceed Tolerances: {summary.exceed_tolerances}    Mean Joint Movement: {summary.mean_joint_movement_rad:.5f} rad"
        )
    def telemetry(self, q_deg: np.ndarray, position: np.ndarray, rpy_deg: np.ndarray, goal_error: np.ndarray, diagnostics: IKDiagnostics | object, home_hold: bool, tolerance_deg: np.ndarray | None = None) -> None:
        self.joints.set("  ".join(f"q{i + 1}: {q_deg[i]:+7.2f} deg" for i in range(4)) + "\n" + "  ".join(f"q{i + 5}: {q_deg[i + 4]:+7.2f} deg" for i in range(3))); self.pose.set(f"X: {position[0]:+7.4f} m  Y: {position[1]:+7.4f} m  Z: {position[2]:+7.4f} m\nRoll: {rpy_deg[0]:+7.2f} deg  Pitch: {rpy_deg[1]:+7.2f} deg  Yaw: {rpy_deg[2]:+7.2f} deg"); self.error_state.set("Left: XYZ (mm)     Right: Rx/Ry/Rz (deg)     green: positive     red: negative"); self._draw_goal_error(goal_error)
        self.rotation_tolerance_state.set("Rotation tolerance: inactive" if tolerance_deg is None else f"Tolerance used (T): Rx {tolerance_deg[0]:+.2f}  Ry {tolerance_deg[1]:+.2f}  Rz {tolerance_deg[2]:+.2f} deg")
        if home_hold: self.ik_state.set("Home joint hold — press an enabled Cartesian key to resume"); self._draw_penalty_chart({})
        elif getattr(diagnostics, "controller_mode", "") == "impedance": self.ik_state.set(f"Operational impedance  |wrench|={diagnostics.wrench_norm:.2f} N/Nm   |tau|={diagnostics.torque_norm:.2f} Nm   sigma_min={diagnostics.sigma_min:.4f}"); self._draw_penalty_chart({})
        elif hasattr(diagnostics, "iterations") and diagnostics.controller_mode == "ranged": self.ik_state.set(f"RangedIK  cost={diagnostics.cost:.3f}   iter={diagnostics.iterations:02d}   {diagnostics.elapsed_ms:.1f} ms   sigma_min={diagnostics.sigma_min:.4f}"); self._draw_penalty_chart(diagnostics.task_penalties)
        elif hasattr(diagnostics, "iterations"): self.ik_state.set(f"DLS  objective={diagnostics.cost:.3f}   no iteration   eval={diagnostics.elapsed_ms:.1f} ms   sigma_min={diagnostics.sigma_min:.4f}"); self._draw_penalty_chart(diagnostics.task_penalties)
        elif diagnostics.sigma_min is None: self.ik_state.set(f"DLS: all Cartesian DOFs released | null speed {diagnostics.nullspace_speed:.3f} rad/s"); self._draw_penalty_chart({})
        else: self.ik_state.set(f"DLS: sigma_min={diagnostics.sigma_min:.4f}   manipulability={diagnostics.manipulability:.4g}   null={diagnostics.nullspace_speed:.3f} rad/s"); self._draw_penalty_chart({})
    def close(self) -> None:
        self.running = False
        try: self.root.destroy(); self.wrist.destroy()
        except tk.TclError: pass

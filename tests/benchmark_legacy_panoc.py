"""Quantitative comparison: the pre-port simplified solver vs current PANOC.

The former implementation was overwritten before version control existed.  This
file reconstructs its documented behaviour solely as a repeatable benchmark;
it is not a selectable runtime controller.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from ranged_ik.kinematics import PandaKinematics
from ranged_ik.objective import MotionState, ObjectiveSettings, RangedObjective
from ranged_ik.solver import PANOCSolver
from ranged_ik.types import OptimizerSettings
from teleop.config import SCENE_PATH
from teleop.ik import TargetPose
from teleop.math3d import axis_angle_matrix
from teleop.model import find_handles, set_home


class LegacySimplifiedSolver:
    """The replaced simplified PANOC-like solver, reconstructed for comparison."""

    def __init__(self, settings: OptimizerSettings) -> None:
        self.settings = settings

    def gradient(self, objective: RangedObjective, q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        base = float(objective.evaluate(q))
        gradient = np.zeros_like(q)
        for index in range(q.size):
            probe = q.copy()
            probe[index] = min(upper[index], probe[index] + self.settings.gradient_epsilon)
            width = probe[index] - q[index]
            if width > 1e-14:
                gradient[index] = (float(objective.evaluate(probe)) - base) / width
        return gradient

    @staticmethod
    def half(q: np.ndarray, g: np.ndarray, gamma: float, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step = q - gamma * g
        return step, np.clip(step, lower, upper)

    @staticmethod
    def fbe(cost: float, g: np.ndarray, step: np.ndarray, half: np.ndarray, gamma: float) -> float:
        return cost - 0.5 * gamma * float(g @ g) + 0.5 * float((step - half) @ (step - half)) / gamma

    @staticmethod
    def lbfgs(vector: np.ndarray, s_history: list[np.ndarray], y_history: list[np.ndarray]) -> np.ndarray:
        if not s_history:
            return vector.copy()
        q = vector.copy()
        alphas: list[float] = []
        for s, y in zip(reversed(s_history), reversed(y_history), strict=True):
            rho = 1.0 / max(float(s @ y), 1e-14)
            alpha = rho * float(s @ q)
            q -= alpha * y
            alphas.append(alpha)
        s_last, y_last = s_history[-1], y_history[-1]
        q *= float(s_last @ y_last) / max(float(y_last @ y_last), 1e-14)
        for s, y, alpha in zip(s_history, y_history, reversed(alphas), strict=True):
            rho = 1.0 / max(float(s @ y), 1e-14)
            q += s * (alpha - rho * float(y @ q))
        return q

    def solve(self, objective: RangedObjective, seed: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, float, int, float]:
        started = time.perf_counter()
        q = np.clip(seed.copy(), lower, upper)
        g = self.gradient(objective, q, lower, upper)
        h = np.maximum(1e-6 * q, 1e-12)
        q_lip = np.clip(q + h, lower, upper)
        lip = float(np.linalg.norm(self.gradient(objective, q_lip, lower, upper) - g) / max(np.linalg.norm(q_lip - q), 1e-10))
        gamma = min(0.95 / max(lip, 1e-10), self.settings.max_step)
        s_history: list[np.ndarray] = []
        y_history: list[np.ndarray] = []
        old_q: np.ndarray | None = None
        old_residual: np.ndarray | None = None
        iterations = 0
        for iterations in range(1, self.settings.max_iterations + 1):
            cost = float(objective.evaluate(q))
            step, half = self.half(q, g, gamma, lower, upper)
            residual = q - half
            if np.linalg.norm(residual) < self.settings.gradient_tolerance:
                q = half
                break
            if old_q is not None and old_residual is not None:
                s, y = q - old_q, residual - old_residual
                if float(s @ y) > 1e-10:
                    s_history.append(s); y_history.append(y)
                    if len(s_history) > 10:
                        s_history.pop(0); y_history.pop(0)
            if iterations == 1:
                candidate = half
            else:
                direction = self.lbfgs(residual, s_history, y_history)
                rhs = self.fbe(cost, g, step, half, gamma) - ((1.0 - 0.95) / (4.0 * gamma)) * float(residual @ residual)
                candidate = half
                tau = 1.0
                for _ in range(11):
                    trial = np.clip(q - (1.0 - tau) * residual - tau * direction, lower, upper)
                    trial_cost = float(objective.evaluate(trial))
                    trial_g = self.gradient(objective, trial, lower, upper)
                    trial_step, trial_half = self.half(trial, trial_g, gamma, lower, upper)
                    if self.fbe(trial_cost, trial_g, trial_step, trial_half, gamma) <= rhs:
                        candidate = trial
                        break
                    tau *= 0.5
            old_q, old_residual = q.copy(), residual.copy()
            q = candidate
            g = self.gradient(objective, q, lower, upper)
        return q, float(objective.evaluate(q)), iterations, (time.perf_counter() - started) * 1000.0


def _row(name: str, q: np.ndarray, target: TargetPose, solver: object, objective: RangedObjective, kin: PandaKinematics, lower: np.ndarray, upper: np.ndarray) -> tuple[float, float, float, float]:
    if isinstance(solver, PANOCSolver):
        result = solver.solve(objective, q, lower, upper)
        q_out, cost, elapsed = result.q, result.cost, result.elapsed_ms
    else:
        q_out, cost, _, elapsed = solver.solve(objective, q, lower, upper)  # type: ignore[union-attr]
    error = kin.pose_error(kin.evaluate(q_out), target.position, target.rotation)
    return cost, float(np.linalg.norm(error[:3]) * 1000.0), float(np.linalg.norm(error[3:]) * 180.0 / np.pi), elapsed


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    kin = PandaKinematics(model, handles)
    q = data.qpos[handles.qpos_ids].copy()
    state = kin.evaluate(q)
    settings = OptimizerSettings(max_iterations=12, max_time_s=10.0)
    cases = (
        ("X +20 mm", np.array((0.020, 0.0, 0.0)), np.eye(3)),
        ("Ry +4.5 deg", np.zeros(3), axis_angle_matrix(np.array((0.0, 1.0, 0.0)), np.deg2rad(4.5))),
        ("mixed", np.array((0.015, -0.015, 0.010)), axis_angle_matrix(np.array((1.0, 1.0, 1.0)), np.deg2rad(5.0))),
    )
    print("case                 solver    cost       pos(mm)  rot(deg)  solve(ms)")
    print("-" * 76)
    for label, delta_p, delta_r in cases:
        target = TargetPose(state.position + delta_p, state.rotation @ delta_r)
        objective = RangedObjective(kin, target, np.ones(6, dtype=bool), MotionState(q, q, q), ObjectiveSettings())
        for solver_name, solver in (("legacy", LegacySimplifiedSolver(settings)), ("current", PANOCSolver(settings))):
            cost, pos_mm, rot_deg, elapsed = _row(label, q, target, solver, objective, kin, handles.joint_lower, handles.joint_upper)
            print(f"{label:<20} {solver_name:<8} {cost:9.4f} {pos_mm:8.3f} {rot_deg:9.3f} {elapsed:9.2f}")


if __name__ == "__main__":
    main()

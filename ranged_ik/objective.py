from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from teleop.ik import TargetPose

from .kinematics import PandaKinematics
from .losses import groove, swamp, swamp_groove
from .types import AxisTask, LossParameters, TaskKind


_SELF_COLLISION_PAIRS = tuple(
    (first_link, second_link)
    for first_link in range(6)
    for second_link in range(first_link + 2, 7)
)
_SELF_COLLISION_FIRST = np.fromiter((pair[0] for pair in _SELF_COLLISION_PAIRS), dtype=int)
_SELF_COLLISION_SECOND = np.fromiter((pair[1] for pair in _SELF_COLLISION_PAIRS), dtype=int)
# The serial-frame approximation used by the upstream method has a persistent
# Panda baseline.  Keep it explicit so diagnostics show variation about the
# requested reference rather than a constant 1.70 contribution.
_SELF_COLLISION_DISPLAY_OFFSET = 1.70
# The original manipulability metric has a Panda-specific baseline near 0.9
# in the zero-based task representation used by this UI.
_MANIPULABILITY_DISPLAY_OFFSET = 0.90


@dataclass(frozen=True)
class ObjectiveSettings:
    # Full source-reference objective. Hard joint bounds in the PANOC
    # projection remain enabled independently of these soft-task weights.
    position_weight: float = 50.0
    rotation_weight: float = 10.0
    velocity_weight: float = 0.7
    acceleration_weight: float = 0.5
    jerk_weight: float = 0.3
    joint_limit_weight: float = 0.1
    manipulability_weight: float = 1.0
    self_collision_weight: float = 0.01

    @classmethod
    def reference_defaults(cls) -> "ObjectiveSettings":
        """Weights in ``ObjectiveMaster::relaxed_ik`` from the author branch."""
        return cls(
            position_weight=50.0,
            rotation_weight=10.0,
            velocity_weight=0.7,
            acceleration_weight=0.5,
            jerk_weight=0.3,
            joint_limit_weight=0.1,
            manipulability_weight=1.0,
            self_collision_weight=0.01,
        )


@dataclass(frozen=True)
class MotionState:
    xopt: np.ndarray
    previous_state: np.ndarray
    previous_state2: np.ndarray


class RangedObjective:
    """Weighted-sum objective F(χ(q)) from Equation (5)."""

    def __init__(self, kinematics: PandaKinematics, target: TargetPose, active_dofs: np.ndarray, motion: MotionState, settings: ObjectiveSettings, axis_tasks: tuple[AxisTask, ...] | None = None, tolerance_rotation: np.ndarray | None = None) -> None:
        self.kinematics = kinematics
        self.target = target
        self.active_dofs = active_dofs
        self.motion = motion
        self.settings = settings
        self.axis_tasks = axis_tasks or tuple(AxisTask(TaskKind.SPECIFIC if active else TaskKind.FREE) for active in active_dofs)
        self.tolerance_rotation = None if tolerance_rotation is None else np.asarray(tolerance_rotation, dtype=float).copy()
        if len(self.axis_tasks) != 6:
            raise ValueError("RangedIK requires exactly six Cartesian axis tasks.")
        self.groove_loss = LossParameters(c=0.1, a2=10.0)
        self.range_loss = LossParameters(c=0.02, a1=1.0, a2=0.01, a3=100.0, n=20)
        self.limit_loss = LossParameters(a1=10.0, a2=10.0, n=20)
        self.manip_loss = LossParameters(c=0.5, a2=0.1)
        self.self_collision_loss = LossParameters(a1=60.0, a2=0.0001, n=30)
        # Task functions are retained verbatim from RangedIK, but each task
        # is shifted by its own theoretical minimum.  The optimizer therefore
        # reports a zero-based total loss without changing task gradients.
        self._pose_minima = tuple(self._pose_task_minimum(task) for task in self.axis_tasks)

    def _pose_task_minimum(self, task: AxisTask) -> float:
        if task.kind is TaskKind.FREE:
            return 0.0
        if task.kind in (TaskKind.SPECIFIC, TaskKind.RANGE):
            return -1.0
        if task.kind is TaskKind.FLAT_RANGE:
            return 0.0
        if task.kind is TaskKind.PREFERRED_RANGE:
            return self._preferred_range_minimum(task)
        raise ValueError(f"Unsupported task kind: {task.kind}")

    def _preferred_range_minimum(self, task: AxisTask) -> float:
        """Numerically obtain the scalar task's global theoretical minimum.

        Swamp-Groove is generally not centred on its preferred goal, so its
        minimum is not always -1.  A dense global scan followed by golden
        refinement makes the shift task-specific while leaving the base loss
        function untouched.
        """
        width = task.upper - task.lower
        margin = max(
            10.0 * max(width, abs(task.goal - task.lower), abs(task.goal - task.upper), self.range_loss.c),
            np.sqrt((self.range_loss.a1 + 2.0 * self.range_loss.a3 + 1.0) / self.range_loss.a2),
        )
        lower = min(task.lower, task.goal) - margin
        upper = max(task.upper, task.goal) + margin
        grid = np.linspace(lower, upper, 2049)
        values = swamp_groove(grid, task.lower, task.upper, task.goal, self.range_loss)
        index = int(np.argmin(values))
        left = grid[max(0, index - 1)]
        right = grid[min(grid.size - 1, index + 1)]
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        for _ in range(64):
            c = right - (right - left) / phi
            d = left + (right - left) / phi
            if swamp_groove(c, task.lower, task.upper, task.goal, self.range_loss) <= swamp_groove(d, task.lower, task.upper, task.goal, self.range_loss):
                right = d
            else:
                left = c
        return float(swamp_groove((left + right) * 0.5, task.lower, task.upper, task.goal, self.range_loss))

    def evaluate(self, q: np.ndarray, include_breakdown: bool = False) -> float | tuple[float, dict[str, float]]:
        use_manipulability = self.settings.manipulability_weight != 0.0
        use_self_collision = self.settings.self_collision_weight != 0.0
        state = self.kinematics.evaluate(q, include_manipulability=use_manipulability, include_link_points=use_self_collision)
        pose_error = self.kinematics.pose_error(state, self.target.position, self.target.rotation, self.tolerance_rotation)
        parts: dict[str, float] = {}
        for index in range(6):
            task = self.axis_tasks[index]
            if task.kind is TaskKind.FREE:
                continue
            weight = self.settings.position_weight if index < 3 else self.settings.rotation_weight
            # Rotational range bounds are signed coordinates in the fixed
            # tolerance frame.  Taking abs() here destroyed the distinction
            # between the lower and upper sides of a ranged/preferred task.
            value_error = pose_error[index]
            if task.kind is TaskKind.SPECIFIC:
                value = groove(value_error, task.goal, self.groove_loss)
            elif task.kind is TaskKind.RANGE:
                if np.isfinite(task.lower) and np.isfinite(task.upper):
                    value = swamp(value_error, task.lower, task.upper, self.range_loss)
                elif np.isfinite(task.upper):
                    # Upper one-sided single-step tolerance: only positive
                    # deviations are discouraged.  The range is selected by
                    # the controller before this solve, so it uses the normal
                    # rotation-task weight rather than a stiff boundary boost.
                    violation = max(value_error - task.upper, 0.0)
                    value = groove(violation, 0.0, self.groove_loss)
                elif np.isfinite(task.lower):
                    # Lower one-sided tolerance mirrors the upper case.
                    violation = max(task.lower - value_error, 0.0)
                    value = groove(violation, 0.0, self.groove_loss)
                else:
                    value = None
            elif task.kind is TaskKind.PREFERRED_RANGE:
                value = swamp_groove(value_error, task.lower, task.upper, task.goal, self.range_loss)
            elif task.kind is TaskKind.FLAT_RANGE:
                # A live step-range is an admissible set, not a request to
                # return to its midpoint. Holding (error=0) and every allowed
                # direction therefore have exactly zero loss. Only a newly
                # proposed step beyond either side is discouraged.
                lower_violation = 0.0 if not np.isfinite(task.lower) else max(task.lower - value_error, 0.0)
                upper_violation = 0.0 if not np.isfinite(task.upper) else max(value_error - task.upper, 0.0)
                value = (
                    float(groove(lower_violation, 0.0, self.groove_loss)) + 1.0
                    + float(groove(upper_violation, 0.0, self.groove_loss)) + 1.0
                )
            else:  # defensive guard should a future enum member be added
                raise ValueError(f"Unsupported task kind: {task.kind}")
            if value is not None:
                parts[f"pose_{index}_{task.kind.value}"] = weight * (float(value) - self._pose_minima[index])
            if task.kind in (TaskKind.RANGE, TaskKind.FLAT_RANGE) and task.preference_weight > 0.0:
                # Dynamic VLA intent is deliberately separate from the RANGE
                # wall. It attracts this cycle toward its commanded target,
                # while weight=0 recovers Equally Valid Goals exactly.
                preference = float(groove(value_error, task.preference_goal, self.groove_loss)) + 1.0
                parts[f"pose_{index}_intent"] = weight * task.preference_weight * preference

        if self.settings.velocity_weight != 0.0:
            parts["velocity"] = self.settings.velocity_weight * (float(groove(np.linalg.norm(q - self.motion.xopt), 0.0, self.groove_loss)) + 1.0)
        if self.settings.acceleration_weight != 0.0:
            acceleration = np.linalg.norm((q - self.motion.xopt) - (self.motion.xopt - self.motion.previous_state))
            parts["acceleration"] = self.settings.acceleration_weight * (float(groove(acceleration, 0.0, self.groove_loss)) + 1.0)
        if self.settings.jerk_weight != 0.0:
            jerk = np.linalg.norm(((q - self.motion.xopt) - (self.motion.xopt - self.motion.previous_state)) - ((self.motion.previous_state - self.motion.previous_state2)))
            parts["jerk"] = self.settings.jerk_weight * (float(groove(jerk, 0.0, self.groove_loss)) + 1.0)
        if self.settings.joint_limit_weight != 0.0:
            parts["joint_limits"] = self.settings.joint_limit_weight * (float(np.sum(swamp(q, self.kinematics.handles.joint_lower, self.kinematics.handles.joint_upper, self.limit_loss))) + q.size)
        if use_manipulability:
            assert state.manipulability is not None
            # Constant diagnostic baseline; it leaves the objective gradient
            # and therefore the optimized configuration unchanged.
            parts["manipulability"] = self.settings.manipulability_weight * (float(groove(state.manipulability, 1.0, self.manip_loss)) + 1.0) - _MANIPULABILITY_DISPLAY_OFFSET
        collision_loss = 0.0
        # Equivalent to the author's loops j=0..n-3, k=j+2..n-1.
        # Each link is a centreline capsule whose radius is fixed at 5 cm.
        if use_self_collision:
            assert state.link_points is not None
            clearances = self._segment_distances(state.link_points) - 0.05
            collision_loss = float(np.sum(swamp(clearances, 0.02, 1.5, self.self_collision_loss))) + clearances.size
            # This is a constant shift, hence it does not alter the optimizer
            # gradient or its solution; it only re-zeroes the reported term.
            parts["self_collision"] = self.settings.self_collision_weight * collision_loss - _SELF_COLLISION_DISPLAY_OFFSET
        total = float(sum(parts.values()))
        return (total, parts) if include_breakdown else total

    @staticmethod
    def _segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
        """Euclidean distance between two finite 3-D centreline segments."""
        u, v, w = a1 - a0, b1 - b0, a0 - b0
        uu, uv, vv = float(u @ u), float(u @ v), float(v @ v)
        uw, vw = float(u @ w), float(v @ w)
        denominator = uu * vv - uv * uv
        candidates: list[tuple[float, float]] = []
        # Interior stationary point, when the two centre lines are not parallel.
        if denominator > 1e-14:
            s = (uv * vw - vv * uw) / denominator
            t = (uu * vw - uv * uw) / denominator
            if 0.0 <= s <= 1.0 and 0.0 <= t <= 1.0:
                candidates.append((s, t))
        # The remaining minima are on the four boundary edges of [0,1]^2.
        if vv > 1e-14:
            candidates.extend(((0.0, np.clip(vw / vv, 0.0, 1.0)), (1.0, np.clip((vw + uv) / vv, 0.0, 1.0))))
        if uu > 1e-14:
            candidates.extend(((np.clip(-uw / uu, 0.0, 1.0), 0.0), (np.clip((uv - uw) / uu, 0.0, 1.0), 1.0)))
        if not candidates:
            candidates.append((0.0, 0.0))
        return min(float(np.linalg.norm(w + s * u - t * v)) for s, t in candidates)

    @staticmethod
    def _segment_distances(points: np.ndarray) -> np.ndarray:
        """Exact batched counterpart of :meth:`_segment_distance` for 15 pairs.

        The candidate set is identical to the scalar routine: one interior
        stationary point and the four box-boundary minima.  Keeping it in
        NumPy removes hundreds of tiny Python/NumPy calls per objective value.
        """
        a0 = points[_SELF_COLLISION_FIRST]
        a1 = points[_SELF_COLLISION_FIRST + 1]
        b0 = points[_SELF_COLLISION_SECOND]
        b1 = points[_SELF_COLLISION_SECOND + 1]
        u, v, w = a1 - a0, b1 - b0, a0 - b0
        uu = np.einsum("ij,ij->i", u, u)
        uv = np.einsum("ij,ij->i", u, v)
        vv = np.einsum("ij,ij->i", v, v)
        uw = np.einsum("ij,ij->i", u, w)
        vw = np.einsum("ij,ij->i", v, w)
        denominator = uu * vv - uv * uv
        eps = 1e-14

        def distance(s: np.ndarray, t: np.ndarray) -> np.ndarray:
            delta = w + s[:, None] * u - t[:, None] * v
            return np.sqrt(np.einsum("ij,ij->i", delta, delta))

        s_interior = np.divide(uv * vw - vv * uw, denominator, out=np.zeros_like(denominator), where=denominator > eps)
        t_interior = np.divide(uu * vw - uv * uw, denominator, out=np.zeros_like(denominator), where=denominator > eps)
        interior = distance(s_interior, t_interior)
        interior[(denominator <= eps) | (s_interior < 0.0) | (s_interior > 1.0) | (t_interior < 0.0) | (t_interior > 1.0)] = np.inf

        t_at_start = np.clip(np.divide(vw, vv, out=np.zeros_like(vv), where=vv > eps), 0.0, 1.0)
        t_at_end = np.clip(np.divide(vw + uv, vv, out=np.zeros_like(vv), where=vv > eps), 0.0, 1.0)
        s_at_start = np.clip(np.divide(-uw, uu, out=np.zeros_like(uu), where=uu > eps), 0.0, 1.0)
        s_at_end = np.clip(np.divide(uv - uw, uu, out=np.zeros_like(uu), where=uu > eps), 0.0, 1.0)
        return np.minimum.reduce((
            interior,
            distance(np.zeros_like(uu), t_at_start),
            distance(np.ones_like(uu), t_at_end),
            distance(s_at_start, np.zeros_like(vv)),
            distance(s_at_end, np.ones_like(vv)),
        ))

    def penalty_breakdown(self, parts: dict[str, float]) -> dict[str, float]:
        """Group the already zero-based task losses for the percentage chart."""
        pose = sum(max(0.0, value) for name, value in parts.items() if name.startswith("pose_"))
        smooth = sum(max(0.0, parts.get(name, 0.0)) for name in ("velocity", "acceleration", "jerk"))
        joint_limits = max(0.0, parts.get("joint_limits", 0.0))
        manipulability = max(0.0, parts.get("manipulability", 0.0))
        self_collision = max(0.0, parts.get("self_collision", 0.0))
        return {
            "Pose tracking": max(0.0, pose),
            "Motion smoothness": smooth,
            "Joint limits": joint_limits,
            "Manipulability": manipulability,
            "Self collision": self_collision,
        }

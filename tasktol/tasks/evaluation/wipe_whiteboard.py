"""Erase visual ink as the cloth sweeps over the board."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ...config import WHITEBOARD_POINTS_PER_STROKE, WHITEBOARD_STROKES

_MIN_CLOTH_UP_ALIGNMENT = 0.8
_INK_OVERLAP_MARGIN_M = 0.0018
BENCHMARK_WHITEBOARD_WIPE_GAP_M = 0.010


class WipeWhiteboardEvaluator:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData | None, *,
                 maximum_wipe_gap_m: float = 0.0) -> None:
        del data
        if not np.isfinite(maximum_wipe_gap_m) or maximum_wipe_gap_m < 0.0:
            raise ValueError("Whiteboard wipe gap must be finite and nonnegative")
        self.model = model
        self.maximum_wipe_gap_m = maximum_wipe_gap_m
        self.board_geom = int(model.geom("wipe_board_surface").id)
        self.eraser_body = int(model.body("board_eraser").id)
        self.cloth_geoms = tuple(int(model.geom(name).id) for name in (
            "board_eraser_cloth_center", "board_eraser_cloth_left",
            "board_eraser_cloth_right",
        ))
        self.strokes = tuple(
            tuple(int(model.geom(f"wipe_mark_{row}_{point:02d}").id)
                  for point in range(WHITEBOARD_POINTS_PER_STROKE))
            for row in range(WHITEBOARD_STROKES)
        )
        self.marks = tuple(mark for stroke in self.strokes for mark in stroke)
        self.remaining = set(self.marks)
        self.contact_observed = False
        self._wipe_range_observed = False
        self.swipe_observed = False
        self._last_contact_xy: np.ndarray | None = None
        self._contact_travel_m = 0.0

    @property
    def success(self) -> bool:
        return self._wipe_range_observed and not self.remaining

    @property
    def should_abort(self) -> bool:
        return False

    def observe_contacts(
        self, data: mujoco.MjData, frame_index: int, time_s: float,
    ) -> None:
        del frame_index, time_s
        touching = set()
        for contact in data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.board_geom in pair:
                touching.update(pair.intersection(self.cloth_geoms))
        touching = {
            geom_id for geom_id in touching
            if data.geom_xmat[geom_id].reshape(3, 3)[2, 2] >= _MIN_CLOTH_UP_ALIGNMENT
        }
        self.contact_observed |= bool(touching)
        eligible = self._cloth_near_board(data, touching) if self.maximum_wipe_gap_m else touching
        if not eligible:
            self._last_contact_xy = None
            self._contact_travel_m = 0.0
            return
        self._wipe_range_observed = True
        contact_xy = data.xpos[self.eraser_body, :2].copy()
        if self._last_contact_xy is not None:
            self._contact_travel_m += float(np.linalg.norm(
                contact_xy - self._last_contact_xy
            ))
        self._last_contact_xy = contact_xy
        self.swipe_observed |= self._contact_travel_m >= 0.003
        if not self.swipe_observed:
            return
        for cloth_id in eligible:
            center = data.geom_xpos[cloth_id]
            rotation = data.geom_xmat[cloth_id].reshape(3, 3)
            half = self.model.geom_size[cloth_id]
            if self.maximum_wipe_gap_m:
                self._erase_below_cloth(data, center, rotation, half)
                continue
            for mark_id in tuple(self.remaining):
                local = rotation.T @ (data.geom_xpos[mark_id] - center)
                if (abs(local[0]) <= half[0] + _INK_OVERLAP_MARGIN_M
                        and abs(local[1]) <= half[1] + _INK_OVERLAP_MARGIN_M):
                    self.model.geom_rgba[mark_id, 3] = 0.0
                    self.remaining.remove(mark_id)

    def _board_surface(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        normal = data.geom_xmat[self.board_geom].reshape(3, 3)[:, 2]
        top = data.geom_xpos[self.board_geom] + normal * self.model.geom_size[self.board_geom, 2]
        return top, normal

    def _cloth_near_board(self, data: mujoco.MjData, touching: set[int]) -> set[int]:
        top, normal = self._board_surface(data)
        eligible = touching.copy()
        for cloth_id in self.cloth_geoms:
            rotation = data.geom_xmat[cloth_id].reshape(3, 3)
            alignment = rotation[:, 2] @ normal
            if alignment < _MIN_CLOTH_UP_ALIGNMENT:
                continue
            half = self.model.geom_size[cloth_id]
            height = (data.geom_xpos[cloth_id] - top) @ normal - half[2] * alignment
            spread = np.abs(normal @ rotation[:, :2]) @ half[:2]
            if height - spread <= self.maximum_wipe_gap_m + 1e-9 and height + spread >= 0.0:
                eligible.add(cloth_id)
        return eligible

    def _erase_below_cloth(self, data, center, rotation, half) -> None:
        if not self.remaining:
            return
        top, normal = self._board_surface(data)
        cloth_normal = rotation[:, 2]
        mark_ids = np.fromiter(self.remaining, dtype=int)
        marks = data.geom_xpos[mark_ids] - top
        surface_points = top + marks - np.outer(marks @ normal, normal)
        bottom = center - half[2] * cloth_normal
        gaps = ((bottom - surface_points) @ cloth_normal) / (normal @ cloth_normal)
        projected = surface_points + np.outer(gaps, normal)
        local_xy = (projected - bottom) @ rotation[:, :2]
        covered = np.all(np.abs(local_xy) <= half[:2] + _INK_OVERLAP_MARGIN_M, axis=1)
        erased = mark_ids[covered & (gaps <= self.maximum_wipe_gap_m + 1e-9)]
        self.model.geom_rgba[erased, 3] = 0.0
        self.remaining.difference_update(erased)

    def observe_frame(
        self, data: mujoco.MjData, gripper_closed: bool,
        frame_index: int = 0, time_s: float = 0.0,
    ) -> None:
        del data, gripper_closed, frame_index, time_s

    def result(self, executor_finished: bool, timed_out: bool = False) -> dict[str, Any]:
        success = bool(executor_finished and self.success)
        return {
            "success": success,
            "termination_reason": (
                "success" if success else "timeout" if timed_out
                else "planner_incomplete" if not executor_finished
                else "ink_remaining"
            ),
            "subgoals": {
                "cloth_contacted_board": self.contact_observed,
                "cloth_swiped_board": self.swipe_observed,
                "all_marks_erased": not self.remaining,
                **({"cloth_within_wipe_range": self._wipe_range_observed}
                   if self.maximum_wipe_gap_m else {}),
            },
            "final_conditions": {
                "marks_total": len(self.marks),
                "marks_remaining": len(self.remaining),
                **({"maximum_wipe_gap_m": self.maximum_wipe_gap_m}
                   if self.maximum_wipe_gap_m else {}),
                "marks_remaining_by_stroke": tuple(
                    sum(mark in self.remaining for mark in stroke)
                    for stroke in self.strokes
                ),
            },
            "collision": None,
            "knocked_over": None,
        }


__all__ = ("WipeWhiteboardEvaluator",)

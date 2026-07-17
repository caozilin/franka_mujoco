"""Object-only scene variants sharing the Panda workcell, table and cameras."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class _ObjectState:
    body_name: str
    scene_name: str
    qpos: tuple[float, ...] | None = None


class SceneManager:
    """Toggle object groups without rebuilding the common workcell XML."""

    NAMES = (
        "Blocks", "Pen + holder", "Pot + lid", "Water bottles", "Fruits",
        "Packaged food", "Tableware", "Screwdrivers", "Sports balls", "Cups",
        "Cylindrical containers", "Rectangular objects", "RoboCasa saucepans",
    )
    _OBJECTS = (
        _ObjectState("teleop_cube", "Blocks", (0.47, 0.0, 0.290, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("teleop_tall_block", "Blocks", (0.59, 0.12, 0.320, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("teleop_plate", "Blocks"),
        _ObjectState("teleop_ball", "Blocks", (0.48, -0.14, 0.295, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("teleop_cylinder", "Blocks", (0.45, 0.17, 0.315, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("teleop_pen", "Pen + holder", (0.45, -0.13, 0.293, 0.70710678, 0.0, 0.70710678, 0.0)),
        _ObjectState("teleop_pen_holder", "Pen + holder"),
        _ObjectState("teleop_pot", "Pot + lid"),
        _ObjectState("teleop_pot_lid", "Pot + lid", (0.53, -0.05, 0.365, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("teleop_pot_lift", "Pot + lid"),
        _ObjectState("teleop_pot_lift_lid", "Pot + lid", (0.53, 0.18, 0.365, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("water_nongfu_550", "Water bottles", (0.56, -0.18, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("water_cestbon_555", "Water bottles", (0.56, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("water_ganten_570", "Water bottles", (0.56, 0.18, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("water_nongfu_550_bare", "Water bottles", (0.39, -0.18, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("water_cestbon_555_bare", "Water bottles", (0.39, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("water_ganten_570_bare", "Water bottles", (0.39, 0.18, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_banana", "Fruits", (0.42, -0.20, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_strawberry", "Fruits", (0.39, -0.04, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_apple", "Fruits", (0.50, -0.10, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_lemon", "Fruits", (0.61, -0.20, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_peach", "Fruits", (0.62, -0.07, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_pear", "Fruits", (0.50, 0.07, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_orange", "Fruits", (0.62, 0.08, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("fruit_plum", "Fruits", (0.62, 0.20, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_master_chef_can", "Packaged food", (0.42, -0.16, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_cracker_box", "Packaged food", (0.51, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_sugar_box", "Packaged food", (0.60, 0.18, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_bowl_white", "Tableware", (0.62, -0.25, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_bowl_red", "Tableware", (0.62, 0.25, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_mug_white", "Tableware", (0.61, -0.075, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_mug_red", "Tableware", (0.61, 0.075, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_plate_white", "Tableware", (0.42, -0.23, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_plate_red", "Tableware", (0.42, 0.23, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_phillips_screwdriver", "Screwdrivers", (0.47, -0.10, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_flat_screwdriver", "Screwdrivers", (0.56, 0.11, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_baseball", "Sports balls", (0.43, -0.12, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_tennis_ball", "Sports balls", (0.52, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_golf_ball", "Sports balls", (0.61, 0.12, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_cup_small", "Cups", (0.42, -0.15, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_cup_medium", "Cups", (0.52, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("ycb_cup_large", "Cups", (0.62, 0.17, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_tuna_can", "Cylindrical containers", (0.42, -0.28, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_allergen_bottle", "Cylindrical containers", (0.42, -0.14, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_probiotic_bottle", "Cylindrical containers", (0.42, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_tomato_can", "Cylindrical containers", (0.42, 0.14, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_5_htp", "Cylindrical containers", (0.42, 0.28, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_borage_gla", "Cylindrical containers", (0.58, -0.21, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_pet_dophilus_powder", "Cylindrical containers", (0.58, -0.07, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_beta_glucan", "Cylindrical containers", (0.58, 0.07, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("container_bifidus_balance", "Cylindrical containers", (0.58, 0.21, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("rect_cracker_box", "Rectangular objects", (0.60, -0.24, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("rect_fondant_box", "Rectangular objects", (0.60, -0.08, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("rect_invitation_kit", "Rectangular objects", (0.60, 0.08, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("rect_three_ink_pack", "Rectangular objects", (0.60, 0.24, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("rect_elderberry_box", "Rectangular objects", (0.42, 0.0, 0.275, 1.0, 0.0, 0.0, 0.0)),
        _ObjectState("robocasa_saucepan_002", "RoboCasa saucepans", (0.42, -0.24, 0.320818615, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_lid_002", "RoboCasa saucepans", (0.42138211, -0.23993880, 0.34092745, 0.70736910, -0.00404686, 0.00365721, -0.70682332)),
        _ObjectState("robocasa_saucepan_003", "RoboCasa saucepans", (0.42, 0.0, 0.313306210, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_lid_003", "RoboCasa saucepans", (0.41980703, 0.00006922, 0.36773891, 0.70734408, 0.00393882, -0.00391417, -0.70684759)),
        _ObjectState("robocasa_saucepan_004", "RoboCasa saucepans", (0.42, 0.24, 0.319769755, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_lid_004", "RoboCasa saucepans", (0.41973659, 0.23948385, 0.35501841, 0.73669940, -0.00039316, -0.00065884, -0.67621994)),
        _ObjectState("robocasa_saucepan_006", "RoboCasa saucepans", (0.63, -0.24, 0.306401235, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_lid_006", "RoboCasa saucepans", (0.63016060, -0.23995283, 0.34028003, 0.70715346, 0.00018732, -0.00001235, 0.70706007)),
        _ObjectState("robocasa_saucepan_008", "RoboCasa saucepans", (0.63, 0.0, 0.315015655, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_lid_008", "RoboCasa saucepans", (0.63011829, 0.00014086, 0.37162051, 0.70717253, 0.00000073, 0.00035361, 0.70704094)),
        _ObjectState("robocasa_saucepan_013", "RoboCasa saucepans", (0.63, 0.24, 0.313531610, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_lid_013", "RoboCasa saucepans", (0.63042156, 0.23967746, 0.36787542, 0.70409183, 0.00052488, 0.00024553, 0.71010870)),
    )

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.current_name = self.NAMES[0]
        self._geoms: dict[str, np.ndarray] = {}
        self._body_ids: dict[str, int] = {}
        self._body_positions: dict[str, np.ndarray] = {}
        self._joint_addresses: dict[str, tuple[int, int]] = {}
        self._workspace_offset = np.zeros(3)
        self._geom_contype = model.geom_contype.copy()
        self._geom_conaffinity = model.geom_conaffinity.copy()
        self._geom_rgba = model.geom_rgba.copy()
        for object_state in self._OBJECTS:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_state.body_name)
            if body_id < 0:
                raise RuntimeError(f"Scene body not found: {object_state.body_name}")
            self._body_ids[object_state.body_name] = body_id
            self._body_positions[object_state.body_name] = model.body_pos[body_id].copy()
            # Imported assets may keep visual and collision geoms in nested
            # child bodies. Treat the complete subtree as one scene object so
            # switching scenes hides and disables every associated geom.
            descendant_ids = [
                candidate for candidate in range(model.nbody)
                if self._is_descendant(candidate, body_id)
            ]
            self._geoms[object_state.body_name] = np.flatnonzero(
                np.isin(model.geom_bodyid, descendant_ids)
            )
            if object_state.qpos is not None:
                joint_id = int(model.body_jntadr[body_id])
                self._joint_addresses[object_state.body_name] = (
                    int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]),
                )

    def _is_descendant(self, candidate_id: int, root_id: int) -> bool:
        while candidate_id > root_id:
            candidate_id = int(self.model.body_parentid[candidate_id])
        return candidate_id == root_id

    def activate(self, data: mujoco.MjData, scene_name: str) -> None:
        """Reset and expose one object group at the current workspace offset."""
        if scene_name not in self.NAMES:
            raise ValueError(f"Unknown scene: {scene_name}")
        for object_state in self._OBJECTS:
            body_id = self._body_ids[object_state.body_name]
            geom_ids = self._geoms[object_state.body_name]
            active = object_state.scene_name == scene_name
            if active:
                self.model.geom_contype[geom_ids] = self._geom_contype[geom_ids]
                self.model.geom_conaffinity[geom_ids] = self._geom_conaffinity[geom_ids]
                self.model.geom_rgba[geom_ids] = self._geom_rgba[geom_ids]
            else:
                self.model.geom_contype[geom_ids] = 0
                self.model.geom_conaffinity[geom_ids] = 0
                self.model.geom_rgba[geom_ids] = self._geom_rgba[geom_ids]
                self.model.geom_rgba[geom_ids, 3] = 0.0
            if object_state.qpos is None:
                self.model.body_pos[body_id] = (
                    self._body_positions[object_state.body_name] + self._workspace_offset
                )
                continue
            qpos_address, dof_address = self._joint_addresses[object_state.body_name]
            if active:
                initial_qpos = np.asarray(object_state.qpos, dtype=float).copy()
                initial_qpos[:3] += self._workspace_offset
                data.qpos[qpos_address:qpos_address + 7] = initial_qpos
            else:
                # Hidden dynamic objects remain below the workcell, where
                # gravity cannot reintroduce an invisible collision.
                data.qpos[qpos_address:qpos_address + 7] = (-10.0, -10.0, -10.0, 1.0, 0.0, 0.0, 0.0)
            data.qvel[dof_address:dof_address + 6] = 0.0
        self.current_name = scene_name
        mujoco.mj_forward(self.model, data)

    def set_workspace_offset(self, data: mujoco.MjData, offset: np.ndarray) -> None:
        """Move all tabletop objects with the randomized work surface."""
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (3,):
            raise ValueError("Workspace offset must contain X, Y and Z")
        self._workspace_offset = offset.copy()
        self.activate(data, self.current_name)

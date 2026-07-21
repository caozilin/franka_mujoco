"""Object-only scene variants sharing the Panda workcell, table and cameras."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..config import WORKCELL_ELEVATION_M


@dataclass(frozen=True)
class _ObjectState:
    body_name: str
    scene_name: str
    qpos: tuple[float, ...] | None = None


@dataclass(frozen=True)
class LayoutObject:
    """Current root pose and collision geometry for one scene object."""

    body_name: str
    position: np.ndarray
    quaternion: np.ndarray
    geom_ids: np.ndarray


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
        _ObjectState("robocasa_lid_002", "RoboCasa saucepans", (0.42, -0.24, 0.379818615, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_saucepan_003", "RoboCasa saucepans", (0.42, 0.0, 0.313306210, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_lid_003", "RoboCasa saucepans", (0.42, 0.0, 0.372306210, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_saucepan_004", "RoboCasa saucepans", (0.42, 0.24, 0.319769755, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_lid_004", "RoboCasa saucepans", (0.42, 0.24, 0.378769755, 0.707106781, 0.0, 0.0, -0.707106781)),
        _ObjectState("robocasa_saucepan_006", "RoboCasa saucepans", (0.63, -0.24, 0.306401235, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_lid_006", "RoboCasa saucepans", (0.63, -0.24, 0.365401235, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_saucepan_008", "RoboCasa saucepans", (0.63, 0.0, 0.315015655, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_lid_008", "RoboCasa saucepans", (0.629990275, 0.0, 0.374015655, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_saucepan_013", "RoboCasa saucepans", (0.63, 0.24, 0.313531610, 0.707106781, 0.0, 0.0, 0.707106781)),
        _ObjectState("robocasa_lid_013", "RoboCasa saucepans", (0.63, 0.24, 0.372531610, 0.707106781, 0.0, 0.0, 0.707106781)),
    )

    @classmethod
    def body_names(cls, scene_name: str | None = None) -> tuple[str, ...]:
        return tuple(
            item.body_name for item in cls._OBJECTS
            if scene_name is None or item.scene_name == scene_name
        )

    def __init__(self, model: mujoco.MjModel, loaded_scene: str | None = None) -> None:
        self.model = model
        if loaded_scene is not None and loaded_scene not in self.NAMES:
            raise ValueError(f"Unknown loaded scene: {loaded_scene}")
        self.loaded_scene = loaded_scene
        self.current_name = loaded_scene or self.NAMES[0]
        self._geoms: dict[str, np.ndarray] = {}
        self._body_ids: dict[str, int] = {}
        self._body_positions: dict[str, np.ndarray] = {}
        self._body_quaternions: dict[str, np.ndarray] = {}
        self._joint_addresses: dict[str, tuple[int, int]] = {}
        # Registry poses are authored in the original table coordinate system.
        # Add the fixed physical-workcell elevation before any seeded table
        # randomization offset.
        self._base_workspace_offset = np.array((0.0, 0.0, WORKCELL_ELEVATION_M))
        self._workspace_offset = self._base_workspace_offset.copy()
        self._geom_contype = model.geom_contype.copy()
        self._geom_conaffinity = model.geom_conaffinity.copy()
        self._geom_rgba = model.geom_rgba.copy()
        object_states = tuple(
            state for state in self._OBJECTS
            if loaded_scene is None or state.scene_name == loaded_scene
        )
        self._object_states = object_states
        for object_state in object_states:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_state.body_name)
            if body_id < 0:
                raise RuntimeError(f"Scene body not found: {object_state.body_name}")
            self._body_ids[object_state.body_name] = body_id
            self._body_positions[object_state.body_name] = model.body_pos[body_id].copy()
            self._body_quaternions[object_state.body_name] = model.body_quat[body_id].copy()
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
        if self.loaded_scene is not None and scene_name != self.loaded_scene:
            raise RuntimeError(
                f"Model contains only {self.loaded_scene!r}; scene {scene_name!r} requires a process reload."
            )
        for object_state in self._object_states:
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
                self.model.body_quat[body_id] = self._body_quaternions[object_state.body_name]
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

    def layout_objects(self, data: mujoco.MjData) -> tuple[LayoutObject, ...]:
        """Return active top-level objects in deterministic registry order."""
        result: list[LayoutObject] = []
        for state in self._object_states:
            if state.scene_name != self.current_name:
                continue
            body_id = self._body_ids[state.body_name]
            if state.qpos is None:
                position = self.model.body_pos[body_id].copy()
                quaternion = self.model.body_quat[body_id].copy()
            else:
                qpos_address, _ = self._joint_addresses[state.body_name]
                position = data.qpos[qpos_address:qpos_address + 3].copy()
                quaternion = data.qpos[qpos_address + 3:qpos_address + 7].copy()
            result.append(LayoutObject(
                state.body_name, position, quaternion,
                self._geoms[state.body_name].copy(),
            ))
        return tuple(result)

    def set_layout_pose(
        self,
        data: mujoco.MjData,
        body_name: str,
        position: np.ndarray,
        quaternion: np.ndarray,
    ) -> None:
        """Set one fixed or free scene-object root pose without changing type."""
        position = np.asarray(position, dtype=float)
        quaternion = np.asarray(quaternion, dtype=float)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError("Layout pose requires XYZ and a MuJoCo quaternion")
        body_id = self._body_ids[body_name]
        if body_name in self._joint_addresses:
            qpos_address, dof_address = self._joint_addresses[body_name]
            data.qpos[qpos_address:qpos_address + 3] = position
            data.qpos[qpos_address + 3:qpos_address + 7] = quaternion
            data.qvel[dof_address:dof_address + 6] = 0.0
        else:
            self.model.body_pos[body_id] = position
            self.model.body_quat[body_id] = quaternion

    def set_workspace_offset(self, data: mujoco.MjData, offset: np.ndarray) -> None:
        """Move all tabletop objects with the randomized work surface."""
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (3,):
            raise ValueError("Workspace offset must contain X, Y and Z")
        self._workspace_offset = self._base_workspace_offset + offset
        self.activate(data, self.current_name)

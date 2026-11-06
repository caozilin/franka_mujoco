"""Lying rectangular-block placement in matched narrow wooden boxes."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from tasktol.benchmark.environment import (
    BenchmarkEnvironmentConfig,
    MuJoCoVLABenchmarkEnvironment,
)
from tasktol.benchmark.runner import BenchmarkCase, BenchmarkRunner
from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.data.task_sets import training_tasks
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import BOX_TO_NARROW_BOX_SCENE, SceneManager
from tasktol.tasks.catalog import BOX_TO_NARROW_BOX_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.registry import create_task_evaluator, registered_tasks
from tasktol.tolerance.annotations import static_stage_rotation_masks


SCENE = BOX_TO_NARROW_BOX_SCENE
TASK = BOX_TO_NARROW_BOX_TASK
SPECS = {
    "large": ((0.100, 0.070, 0.070), (0.170, 0.100)),
    "medium": ((0.080, 0.060, 0.060), (0.150, 0.090)),
    "small": ((0.070, 0.040, 0.040), (0.140, 0.070)),
}
COLORS = {
    (88, 12, 10),
    (95, 78, 8),
    (58, 22, 82),
    (12, 72, 28),
    (10, 56, 92),
    (95, 38, 8),
}


def _activated(variant_index: int = 0):
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model)
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene=SCENE)
    manager.select_variant_index(variant_index)
    manager.activate(data, SCENE)
    return model, data, handles, manager


def test_three_block_box_pairs_have_requested_dimensions_and_clearance() -> None:
    model = load_scene_model(SCENE, "panda")
    assert SceneManager._SEEDED_VARIANTS[SCENE] == (
        ("narrow_box_block_small", "block_narrow_box_small"),
        ("narrow_box_block_medium", "block_narrow_box_medium"),
        ("narrow_box_block_large", "block_narrow_box_large"),
    )
    for size, (block_size, box_size) in SPECS.items():
        block = model.geom(f"narrow_box_block_{size}_geom")
        bottom = model.geom(f"block_narrow_box_{size}_bottom")
        interior = model.site(f"block_narrow_box_{size}_interior_site")
        local_dimensions = 2.0 * block.size[:3]
        length, width, height = (
            local_dimensions[2], local_dimensions[0], local_dimensions[1],
        )
        np.testing.assert_allclose((length, width, height), block_size)
        assert block.type == mujoco.mjtGeom.mjGEOM_BOX
        assert block.condim == 6 and block.priority == 0
        np.testing.assert_allclose(block.friction, (3.0, 0.05, 0.010))

        outer = 2.0 * bottom.size[:2]
        inner = 2.0 * interior.size[:2]
        np.testing.assert_allclose(outer, box_size)
        np.testing.assert_allclose(inner, np.asarray(box_size) - 0.020)
        np.testing.assert_allclose(inner - (length, width), (0.050, 0.010))
        assert np.isclose(2.0 * bottom.size[2], 0.007)
        assert bottom.condim == 3 and bottom.priority == 1
        for wall in ("left", "right", "front", "back"):
            geom = model.geom(f"block_narrow_box_{size}_wall_{wall}")
            assert np.isclose(2.0 * geom.size[2], 0.052)
            np.testing.assert_allclose(
                geom.friction, (0.05, 0.0001, 0.0001),
            )
        np.testing.assert_allclose(
            bottom.friction, (0.05, 0.0001, 0.0001),
        )


def test_geometry_blocks_and_cubes_use_the_new_universal_sizes() -> None:
    model = load_scene_model("Paper Placement", "panda")
    block_dimensions = {
        "large": (0.070, 0.070, 0.100),
        "medium": (0.060, 0.060, 0.080),
        "small": (0.040, 0.040, 0.070),
    }
    for suffix in ("", "_upright"):
        for size, expected in block_dimensions.items():
            geom = model.geom(f"paper_object_box_{size}{suffix}_geom")
            np.testing.assert_allclose(2.0 * geom.size[:3], expected)
    for legacy_id, expected_edge in ((2, 0.030), (3, 0.040), (4, 0.050)):
        geom = model.geom(f"paper_object_cube_{legacy_id}_geom")
        np.testing.assert_allclose(2.0 * geom.size[:3], expected_edge)


def test_task_training_mask_and_six_seeded_colors_are_registered() -> None:
    assert PresetTaskExecutor.task_names(SCENE) == (TASK,)
    assert (SCENE, TASK) in registered_tasks()
    assert static_stage_rotation_masks(SCENE, TASK) == (
        (0, 1, 0), (0, 1, 0),
    )
    assert any(
        scene.scene_id == "box_to_narrow_box"
        and scene.runtime_scene == SCENE
        and task.task_id == "box_to_narrow_box"
        and task.runtime_task == TASK
        and task.variants.colors == (
            "red", "yellow", "purple", "green", "blue", "orange",
        )
        for scene, task in training_tasks()
    )

    model, data, _, manager = _activated()
    randomizer = ObjectLayoutRandomizer(model, manager)
    observed = set()
    for seed in range(96):
        randomizer.apply(data, seed)
        block = next(
            name for name in manager.active_body_names
            if name.startswith("narrow_box_block_")
        )
        observed.add(tuple(
            int(round(float(value) * 100.0))
            for value in model.geom(f"{block}_geom").rgba[:3]
        ))
    assert observed == COLORS


@pytest.mark.parametrize("variant_index", range(3))
def test_each_matched_size_completes_the_shared_physics_backend(
    variant_index: int,
) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=TASK,
        robot_uid="panda",
        seed=variant_index,
        scene_variant_index=variant_index,
        angle_deg=0,
        controller_mode="sqp_specific",
        maximum_frames=1500,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["final_conditions"]["inside_box"] is True
    assert result.evaluation["final_conditions"]["support_contact"] is True


class _BenchmarkPresetPolicy:
    """Feed expert actions through the same boundary used by an external VLA."""

    def __init__(self, environment: MuJoCoVLABenchmarkEnvironment) -> None:
        self.environment = environment
        self.executor: PresetTaskExecutor | None = None

    def reset(self) -> None:
        assert self.environment.model is not None
        assert self.environment.data is not None
        position, rotation = ee_pose(
            self.environment.data, self.environment.handles,
        )
        self.executor = PresetTaskExecutor(
            self.environment.model, self.environment.handles,
        )
        self.executor.start(
            TASK, SCENE, self.environment.data, position, rotation,
        )

    def infer(self, observation: dict) -> np.ndarray:
        del observation
        assert self.executor is not None
        action = self.executor.rate_scaled_trajectory_action(1.0)
        if action is None:
            return np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])
        return action.value[None, :]


def test_external_vla_benchmark_uses_the_new_scene_and_evaluator(tmp_path) -> None:
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "box_narrow_box_benchmark",
        robot_uid="panda",
        width=64,
        height=48,
        scene_variant_index=0,
        environment_randomization=False,
    ))
    try:
        result = BenchmarkRunner(environment).run_case(
            _BenchmarkPresetPolicy(environment),
            BenchmarkCase(
                scene=SCENE,
                task=TASK,
                seed=0,
                instruction=(
                    "Place the lying rectangular block in the narrow wooden box"
                ),
                maximum_steps=250,
                replan_steps=1,
            ),
        )
        assert environment.model is not None
        assert create_task_evaluator(
            SCENE, TASK, environment.model, environment.data,
        ).object_label == "rectangular block"
    finally:
        environment.close()

    assert result.success, result
    assert result.termination_reason == "success"

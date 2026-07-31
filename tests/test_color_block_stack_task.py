"""Three randomly oriented cubes stacked red-green-purple on paper."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import STACK_COLORED_BLOCKS_TASK


SCENE = "Color Block Stack"
_CUBES = (
    "stack_cube_red",
    "stack_cube_green",
    "stack_cube_purple",
)


def test_all_cube_yaws_are_independently_randomized() -> None:
    model = load_scene_model(SCENE, "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene=SCENE)
    randomizer = ObjectLayoutRandomizer(model, manager)

    layouts = [randomizer.apply(data, seed) for seed in (0, 1, 2)]
    yaw_by_seed = []
    xy_by_seed = []
    for layout in layouts:
        placements = {
            placement.names[0]: placement
            for placement in layout.placements
        }
        yaw_by_seed.append(tuple(
            placements[name].yaw_rad for name in _CUBES
        ))
        xy_by_seed.append(tuple(
            tuple(placements[name].anchor_xy) for name in _CUBES
        ))

    assert np.allclose(xy_by_seed[0], xy_by_seed[1])
    assert np.allclose(xy_by_seed[1], xy_by_seed[2])
    assert len({tuple(np.round(yaws, 6)) for yaws in yaw_by_seed}) == 3
    assert all(
        len({round(yaw, 6) for yaw in yaws}) == len(_CUBES)
        for yaws in yaw_by_seed
    )
    assert all(
        -np.pi <= yaw <= np.pi
        for yaws in yaw_by_seed
        for yaw in yaws
    )


def test_random_yaw_stack_remains_stable_after_release() -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene=SCENE,
        task=STACK_COLORED_BLOCKS_TASK,
        robot_uid="panda",
        seed=0,
        angle_deg=0,
        maximum_frames=750,
    ))
    assert result.success, result.as_dict()
    final = result.evaluation["final_conditions"]
    assert final["support_contacts"] == {
        "red_table": True,
        "red_green": True,
        "green_purple": True,
    }
    assert final["stable"] is True
    assert final["upright"] is True
    assert final["yaw_aligned_to_paper"] is True
    assert max(final["yaw_alignment_errors_deg"].values()) <= 5.0

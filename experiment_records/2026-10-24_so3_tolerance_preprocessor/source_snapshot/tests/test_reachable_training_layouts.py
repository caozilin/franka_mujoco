"""Training layouts stay in the shared high-quality robot workspace."""

from __future__ import annotations

import mujoco
import numpy as np

from tasktol.data.task_sets import TRAINING_DATASET_SCENES
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robots import ROBOT_CHOICES, get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.simulation.scenes import GEOMETRY_TRAINING_SCENES


_MAXIMUM_TASK_CENTRE_RADIUS_M = 0.76


def test_all_training_objects_and_targets_stay_in_quality_workspace() -> None:
    panda_scenes = tuple(dict.fromkeys(
        scene.runtime_scene for scene in TRAINING_DATASET_SCENES
    ))
    failures: list[str] = []
    for robot_uid in ROBOT_CHOICES:
        spec = get_robot_spec(robot_uid)
        runtime_scenes = (
            panda_scenes
            if robot_uid == "panda"
            else GEOMETRY_TRAINING_SCENES
        )
        for scene_name in runtime_scenes:
            model = load_scene_model(scene_name, robot_uid)
            data = mujoco.MjData(model)
            manager = SceneManager(model, loaded_scene=scene_name)
            manager.activate(data, scene_name)
            randomizer = ObjectLayoutRandomizer(model, manager)
            for seed in (-1, 0):
                randomizer.apply(data, seed)
                for item in manager.layout_objects(data):
                    radius = float(np.linalg.norm(
                        item.position[:2] - spec.base_position_m[:2]
                    ))
                    if radius > _MAXIMUM_TASK_CENTRE_RADIUS_M:
                        failures.append(
                            f"{robot_uid}/{scene_name}/seed={seed}/"
                            f"{item.body_name}: {radius:.4f} m"
                        )
    assert not failures, "\n".join(failures)

"""Six strip variants, two charger heads, planning and insertion execution."""

from __future__ import annotations

import mujoco
import pytest

from tasktol.counterfactual.runner import (
    CounterfactualTrialSpec,
    run_counterfactual_trial,
)
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.robots import get_robot_spec
from tasktol.simulation.scenes import SceneManager
from tasktol.tasks.catalog import INSERT_CHARGER_TASK
from tasktol.tasks.planning.presets import PresetTaskExecutor


VARIANT_SEEDS = (
    -1, 29, 3, 19, 2, 12, 38, 4, 1, 20, 5, 7,
)


def test_insert_charger_model_has_six_strips_and_two_pin_counts() -> None:
    model = load_scene_model("Insert Charger", "panda")
    for count in (2, 3, 4):
        for shape in ("round", "rocker"):
            root_name = f"insert_strip_{count}_{shape}"
            root_id = model.body(root_name).id
            outlets = [
                body_id for body_id in range(model.nbody)
                if int(model.body_parentid[body_id]) == root_id
            ]
            assert len(outlets) == count
            for pin_count in (2, 3):
                assert mujoco.mj_name2id(
                    model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    f"{root_name}_socket_{pin_count}pin_site",
                ) >= 0

            root_geoms = [
                geom_id for geom_id in range(model.ngeom)
                if int(model.geom_bodyid[geom_id]) == root_id
            ]
            if shape == "round":
                assert sum(
                    int(model.geom_type[geom_id])
                    == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
                    for geom_id in root_geoms
                ) == 2
            else:
                meshes = {
                    mujoco.mj_id2name(
                        model,
                        mujoco.mjtObj.mjOBJ_MESH,
                        int(model.geom_dataid[geom_id]),
                    )
                    for geom_id in root_geoms
                    if int(model.geom_type[geom_id])
                    == int(mujoco.mjtGeom.mjGEOM_MESH)
                }
                assert {"insert_rocker", "insert_rocker_bezel"} <= meshes

    for pin_count in (2, 3):
        root_name = f"charger_{pin_count}pin"
        body_id = model.body(root_name).id
        pin_geoms = [
            geom_id for geom_id in range(model.ngeom)
            if (
                int(model.geom_bodyid[geom_id]) == body_id
                and (
                    mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_GEOM, geom_id,
                    )
                    or ""
                ).startswith(f"{root_name}_pin_")
            )
        ]
        assert len(pin_geoms) == pin_count
        core = model.geom(f"{root_name}_body_geom")
        assert int(model.geom_type[core.id]) == int(
            mujoco.mjtGeom.mjGEOM_BOX,
        )


def test_insert_charger_seed_variants_cover_all_twelve_pairs() -> None:
    model = load_scene_model("Insert Charger", "panda")
    data = mujoco.MjData(model)
    manager = SceneManager(model, loaded_scene="Insert Charger")
    manager.activate(data, "Insert Charger")
    randomizer = ObjectLayoutRandomizer(model, manager)
    pairs: set[tuple[str, ...]] = set()
    for seed in VARIANT_SEEDS:
        randomizer.apply(data, seed)
        active = manager.active_body_names
        assert len(active) == 2
        assert active[0].startswith("charger_")
        assert active[1].startswith("insert_strip_")
        pairs.add(active)
    assert len(pairs) == 12


def test_insert_charger_plan_ends_fully_inserted() -> None:
    model = load_scene_model("Insert Charger", "panda")
    data = mujoco.MjData(model)
    handles = find_handles(model, get_robot_spec("panda"))
    set_home(model, data, handles)
    manager = SceneManager(model, loaded_scene="Insert Charger")
    manager.activate(data, "Insert Charger")
    ObjectLayoutRandomizer(model, manager).apply(data, -1)
    position, rotation = ee_pose(data, handles)
    executor = PresetTaskExecutor(model, handles)
    executor.start(
        INSERT_CHARGER_TASK,
        "Insert Charger",
        data,
        position,
        rotation,
    )
    phases = tuple(frame.phase for frame in executor.frames)
    assert "Close gripper" in phases
    assert "Align charger pins" in phases
    assert "Insert charger plug" in phases
    assert phases[-1] == "Charger fully inserted"
    assert executor.frames[-1].gripper_closed


@pytest.mark.parametrize("seed", (-1, 29, 2, 12, 1, 20))
def test_insert_charger_nominal_panda_execution(seed: int) -> None:
    result = run_counterfactual_trial(CounterfactualTrialSpec(
        scene="Insert Charger",
        task=INSERT_CHARGER_TASK,
        robot_uid="panda",
        seed=seed,
        angle_deg=0,
        maximum_frames=500,
    ))
    assert result.success, result.as_dict()
    assert result.evaluation["subgoals"]["grasped"] is True
    assert result.evaluation["subgoals"]["aligned"] is True
    assert result.evaluation["subgoals"]["inserted"] is True
    assert result.evaluation["collision"] is None

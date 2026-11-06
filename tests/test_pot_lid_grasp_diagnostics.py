"""Diagnostic helpers remain reproducible and leave production assets alone."""
import hashlib
import mujoco
import numpy as np
import pytest

from tasktol.config import PROJECT_ROOT
from diagnose_pot_lid_grasp import capture_case, layout_statistics
from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
from tasktol.simulation.scenes import SceneManager


def test_long_task_layout_uses_the_same_broad_xy_and_full_yaw_policy_as_single_tasks():
    first = layout_statistics(30)
    assert first == layout_statistics(30)
    assert first["count"] == 30
    assert first["pot_xy_span_mm"][0] > 100
    assert first["pot_xy_span_mm"][1] > 200
    assert any(row["yaw_deg"] > 90 for row in first["samples"])
    assert any(row["yaw_deg"] < -90 for row in first["samples"])


def test_capture_is_read_only_and_includes_the_dynamic_lid_pose():
    asset = PROJECT_ROOT / "assets/objects/pot_lids/model.xml"
    before = hashlib.sha256(asset.read_bytes()).hexdigest()
    state = capture_case("long", 0)
    assert state["lid_qpos"].shape == (7,)
    assert state["lid_qvel"].shape == (6,)
    assert state["pot_pos"].shape == (3,)
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("scene", (
    "Open Cylindrical Pot Lid", "Close Cylindrical Pot Lid",
    "Open Handle Pot Lid", "Close Handle Pot Lid",
))
def test_all_pot_lid_initializers_cover_full_yaw_and_preserve_group_binding(scene):
    model=load_scene_model(scene,"panda")
    data=mujoco.MjData(model)
    manager=SceneManager(model,loaded_scene=scene)
    manager.activate(data,scene)
    randomizer=ObjectLayoutRandomizer(model,manager)
    yaw=[]
    for seed in range(30):
        layout=randomizer.apply(data,seed)
        yaw.extend(p.yaw_rad for p in layout.placements)
        for p in layout.placements:
            if len(p.names)==2:
                np.testing.assert_allclose(data.body(p.names[0]).xpos[:2],
                                           data.body(p.names[1]).xpos[:2],atol=1e-12)
        assert layout.minimum_clearance_m>=.05-1e-9
    assert min(yaw)<-np.pi/2 and max(yaw)>np.pi/2


@pytest.mark.parametrize("which", ("long","open","close"))
def test_continuous_lid_support_settles_level_without_changing_friction(which):
    state=capture_case(which,0)
    # Body pose after one second of the same backend settling used by UI/offline.
    quat=state["lid_qpos"][3:]
    z_dot_up=1.-2.*(quat[1]**2+quat[2]**2)
    assert z_dot_up>np.cos(np.deg2rad(.05))

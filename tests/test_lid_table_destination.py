"""Whole-lid tabletop placement respects pot, pear and edge clearances."""
import mujoco
import numpy as np
import pytest

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer, body_planar_footprint, polygon_distance
from tasktol.simulation.robot import ee_pose, find_handles, set_home
from tasktol.simulation.scenes import SceneManager, ROUND_HANDLE_POT_PEAR_SCENE
from tasktol.tasks.catalog import ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK
from tasktol.tasks.planning.pot_lid import (
    LID_TABLE_EDGE_CLEARANCE_M, LID_OBSTACLE_CLEARANCE_M,
    LID_PLACEMENT_RESERVE_M, lid_table_destination,
)
from tasktol.tasks.planning.presets import PresetTaskExecutor
from tasktol.tasks.planning.types import PlanningInfeasibleError


def case(seed):
    model=load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE,"panda")
    data=mujoco.MjData(model)
    handles=find_handles(model)
    set_home(model,data,handles)
    manager=SceneManager(model,loaded_scene=ROUND_HANDLE_POT_PEAR_SCENE)
    manager.activate(data,ROUND_HANDLE_POT_PEAR_SCENE)
    ObjectLayoutRandomizer(model,manager).apply(data,seed)
    return model,data,handles


def circle(model,xy):
    theta=np.linspace(0,2*np.pi,256,endpoint=False)
    radius=model.site("teleop_pot_lid_footprint").size[0]
    return xy+radius*np.column_stack((np.cos(theta),np.sin(theta)))


def assert_clear(model,data,xy,*,reserve=0.):
    footprint=circle(model,xy)
    table=model.body("work_surface").id
    geom=int(model.body_geomadr[table])
    lower=data.geom_xpos[geom,:2]-model.geom_size[geom,:2]
    upper=data.geom_xpos[geom,:2]+model.geom_size[geom,:2]
    assert np.all(footprint.min(axis=0)>=lower+LID_TABLE_EDGE_CLEARANCE_M+reserve-1e-8)
    assert np.all(footprint.max(axis=0)<=upper-LID_TABLE_EDGE_CLEARANCE_M-reserve+1e-8)
    for name in ("teleop_pot","fruit_task_pear"):
        obstacle=body_planar_footprint(model,data,model.body(name).id,include_visual_geoms=True)
        assert polygon_distance(footprint,obstacle)>=LID_OBSTACLE_CLEARANCE_M+reserve-1e-8


@pytest.mark.parametrize("seed",[-1,0,1,2,3,7,19,27,49,63])
def test_long_task_lid_destination_clears_complete_shapes(seed):
    model,data,handles=case(seed)
    destination=lid_table_destination(model,data,handles)
    assert_clear(model,data,destination[:2],reserve=LID_PLACEMENT_RESERVE_M)
    np.testing.assert_allclose(destination,lid_table_destination(model,data,handles),atol=1e-12)


def test_pear_on_former_preferred_position_forces_a_different_destination():
    model,data,handles=case(0)
    pear=model.body("fruit_task_pear").id
    geoms=np.flatnonzero(model.geom_bodyid==pear)
    masks=model.geom_contype[geoms].copy(),model.geom_conaffinity[geoms].copy()
    model.geom_contype[geoms]=model.geom_conaffinity[geoms]=0
    old=lid_table_destination(model,data,handles)
    model.geom_contype[geoms],model.geom_conaffinity[geoms]=masks
    joint=int(model.body_jntadr[pear])
    address=int(model.jnt_qposadr[joint])
    data.qpos[address:address+2]=old[:2]
    mujoco.mj_forward(model,data)
    destination=lid_table_destination(model,data,handles)
    assert np.linalg.norm(destination[:2]-old[:2])>.10
    assert_clear(model,data,destination[:2],reserve=LID_PLACEMENT_RESERVE_M)


@pytest.mark.parametrize("seed",[0,1,7,27])
def test_final_perturbed_release_keeps_requested_clearance(seed):
    model,data,handles=case(seed)
    executor=PresetTaskExecutor(model,handles)
    executor.start(ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,ROUND_HANDLE_POT_PEAR_SCENE,
        data,*ee_pose(data,handles),episode_seed=seed,nominal_selection_enabled=False)
    grasp=next(f for f in executor.frames if f.phase=="Close gripper")
    release=executor.frames[-1]
    # Recover lid XY from the held EE-to-lid transform, including both grasp
    # and placement noise. The circular plate's footprint is yaw invariant.
    xy=data.body("teleop_pot_lid").xpos[:2]+release.position[:2]-grasp.position[:2]
    assert_clear(model,data,xy)


def test_no_space_is_explicitly_infeasible_instead_of_putting_lid_on_pear():
    model,data,handles=case(0)
    geom=int(model.body_geomadr[model.body("work_surface").id])
    model.geom_size[geom,:2]=(.12,.12)
    mujoco.mj_forward(model,data)
    with pytest.raises(PlanningInfeasibleError,match="No safe tabletop lid destination"):
        lid_table_destination(model,data,handles)

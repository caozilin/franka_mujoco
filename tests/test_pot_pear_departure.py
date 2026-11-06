"""Only obstructed lid-to-pear approaches receive an overhead retreat."""
import mujoco
import numpy as np
import pytest

from tasktol.simulation.loader import load_scene_model
from tasktol.simulation.nominal_plan_table import selection_identity
from tasktol.simulation.randomization.objects import body_planar_footprint, polygon_distance
from tasktol.simulation.robot import ee_pose, find_handles, set_home, set_gripper_fully_open
from tasktol.simulation.scenes import ROUND_HANDLE_POT_PEAR_SCENE, SceneManager
from tasktol.tasks.catalog import ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK, CLOSE_CYLINDRICAL_POT_LID_TASK
from tasktol.tasks.planning.fruit_receptacles import PlaceFruit
from tasktol.tasks.planning.pot_fruit_sequence import (
    PEAR_POT_TRANSIT_CLEARANCE_M, RoundHandlePotPearSequence,
)
from tasktol.tasks.planning.types import MotionLimits, TaskFrame


@pytest.fixture
def scene():
    model=load_scene_model(ROUND_HANDLE_POT_PEAR_SCENE,'panda')
    data=mujoco.MjData(model)
    handles=find_handles(model)
    set_home(model,data,handles)
    set_gripper_fully_open(model,data,handles)
    SceneManager(model,loaded_scene=ROUND_HANDLE_POT_PEAR_SCENE).activate(data,ROUND_HANDLE_POT_PEAR_SCENE)
    pot=data.body('teleop_pot').xpos.copy()
    pear=model.body('fruit_task_pear').id
    address=int(model.jnt_qposadr[int(model.body_jntadr[pear])])
    data.qpos[address:address+2]=pot[:2]+(0.,.32)
    mujoco.mj_forward(model,data)
    rotation=ee_pose(data,handles)[1]
    start=pot+np.array([0.,-.32,.09])
    return model,data,handles,start,rotation


def test_crossing_pot_raises_vertically_before_translation(scene):
    model,data,handles,start,rotation=scene
    planner=RoundHandlePotPearSequence(model,handles)
    frames=planner.plan_pear_subtask(data,start,rotation,MotionLimits())
    raise_frames=[f for f in frames if f.phase=='Raise before approaching pear']
    assert raise_frames
    assert all(not f.gripper_closed for f in raise_frames)
    assert all(np.linalg.norm(f.position[:2]-start[:2])<1e-12 for f in raise_frames)
    assert raise_frames[-1].position[2] > data.body('teleop_pot').xpos[2]+.085+PEAR_POT_TRANSIT_CLEARANCE_M
    np.testing.assert_allclose(raise_frames[-1].rotation,rotation)
    assert any(f.phase=='Descend to pear' for f in frames)
    assert any(f.phase=='Release pear' for f in frames)


def test_clear_same_side_approach_is_bitwise_unchanged(scene):
    model,data,handles,_,rotation=scene
    pear=data.body('fruit_task_pear').xpos
    start=np.array([pear[0],pear[1]+.08,pear[2]+.08])
    expected=PlaceFruit(model,handles,fruit='pear',receptacle='pot',receptacle_body_name='teleop_pot').plan(
        data,start,rotation,MotionLimits(),retract_after_release=True,dwell_after_retract=False)
    actual=RoundHandlePotPearSequence(model,handles).plan_pear_subtask(data,start,rotation,MotionLimits())
    assert len(expected)==len(actual)
    for a,b in zip(actual,expected):
        np.testing.assert_array_equal(a.position,b.position)
        np.testing.assert_array_equal(a.rotation,b.rotation)
        assert a.phase==b.phase and a.gripper_closed==b.gripper_closed


def test_envelope_measurement_never_changes_live_state(scene):
    model,data,handles,start,rotation=scene
    before=data.qpos.copy(),data.qvel.copy(),data.ctrl.copy()
    RoundHandlePotPearSequence(model,handles).plan_pear_subtask(data,start,rotation,MotionLimits())
    for value,expected in zip((data.qpos,data.qvel,data.ctrl),before):
        np.testing.assert_array_equal(value,expected)


def test_taller_handle_changes_required_transit_height(scene):
    model,data,handles,start,rotation=scene
    planner=RoundHandlePotPearSequence(model,handles)
    normal=planner.plan_pear_subtask(data,start,rotation,MotionLimits())
    height=max(f.position[2] for f in normal if f.phase=='Raise before approaching pear')
    model.geom('teleop_pot_handle_left').pos[2] += .12
    mujoco.mj_forward(model,data)
    taller=planner.plan_pear_subtask(data,start,rotation,MotionLimits())
    raised=max(f.position[2] for f in taller if f.phase=='Raise before approaching pear')
    assert raised>height+.07


def test_crossing_that_is_already_high_enough_does_not_raise_again(scene):
    model,data,handles,start,rotation=scene
    planner=RoundHandlePotPearSequence(model,handles)
    goal=start.copy(); goal[1]+=.64
    approach=(TaskFrame(goal,rotation,False,'Move above pear'),)
    required=planner._pot_departure_height(data,start,rotation,approach)
    assert required is not None
    start[2]=goal[2]=required+.01
    assert planner._pot_departure_height(data,start,rotation,approach) is None


def test_finger_sweep_can_trigger_raise_even_when_tcp_line_misses_pot(scene):
    model,data,handles,start,rotation=scene
    footprint=body_planar_footprint(model,data,model.body('teleop_pot').id,include_visual_geoms=True)
    start[0]=float(footprint[:,0].max())+.03
    goal=start.copy();goal[1]+=.64
    assert polygon_distance(np.array((start[:2],goal[:2])),footprint)>0.
    approach=(TaskFrame(goal,rotation,False,'Move above pear'),)
    assert RoundHandlePotPearSequence(model,handles)._pot_departure_height(
        data,start,rotation,approach) is not None


def test_departure_cache_revision_is_only_for_long_pear_task():
    args=dict(scene=ROUND_HANDLE_POT_PEAR_SCENE,robot_uid='panda',episode_seed=81,
        candidates=[dict(candidate_id='grasp0_place0')],domain_randomization_enabled=True)
    identity=selection_identity(task=ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK,**args)
    assert identity['pear_pot_departure_policy']['clearance_m']==.020
    assert 'pear_pot_departure_policy' not in selection_identity(task=CLOSE_CYLINDRICAL_POT_LID_TASK,**args)

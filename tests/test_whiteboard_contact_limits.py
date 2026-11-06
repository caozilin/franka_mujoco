from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import benchmark_whiteboard_contact_limits as benchmark
from tasktol.simulation.loader import load_scene_model


def test_contact_matrix_covers_routine_history_and_extremes_without_controller_tuning():
    cases = benchmark.planned_cases()
    routine = [c for c in cases if c.group == "routine"]
    assert [c.seed for c in routine] == list(range(-1, 64))
    assert all(c.randomized_depth for c in routine)
    assert len({c.key for c in cases}) == len(cases) == 147
    depths = {c.depth_mm for c in cases if c.group == "depth"}
    assert min(depths) == -1 and max(depths) == 8
    assert 2 in depths and 4 in depths and 7 in depths
    assert {c.group for c in cases} == {"routine", "depth", "friction", "thickness", "speed", "grasp"}
    source = Path(benchmark.__file__).read_text()
    assert "mujoco.mj_step(" not in source
    assert "collector._collect_episode(" in source
    assert "physics_observer" in source
    assert "patch.object(tracker" not in source


def test_cloth_variants_preserve_mass_inertia_controller_and_contact_masks():
    model = load_scene_model("Whiteboard", "panda")
    before_gain = model.actuator_gainprm.copy()
    before_bias = model.actuator_biasprm.copy()
    before_mass = model.body_mass.copy()
    before_inertia = model.body_inertia.copy()
    before_contype = model.geom_contype.copy()
    benchmark.configure_cloth(model, benchmark.ContactCase("test", 1, thickness_mm=5., friction=.6))
    assert model.geom(benchmark.CLOTH[0]).size[2] == pytest.approx(.0025)
    assert model.geom(benchmark.CLOTH[1]).size[2] == pytest.approx(.00225)
    for name in benchmark.CLOTH:
        assert model.geom(name).friction[0] == .6
    for before, after in ((before_gain, model.actuator_gainprm), (before_bias, model.actuator_biasprm),
                         (before_mass, model.body_mass), (before_inertia, model.body_inertia),
                         (before_contype, model.geom_contype)):
        np.testing.assert_array_equal(before, after)


def test_recipe_key_changes_with_each_experimental_input():
    case = benchmark.ContactCase("test", 1)
    for changes in (dict(seed=2), dict(depth_mm=2), dict(randomized_depth=True),
                    dict(friction=.6), dict(thickness_mm=5), dict(wipe_speed_m_s=.08), dict(grasp_z_mm=1.5)):
        assert replace(case, **changes).key != case.key


def test_observation_statistics_keep_failure_information():
    assert benchmark.stats([])["maximum"] is None
    report = benchmark.stats([0, 2, 4])
    assert report["mean"] == 2 and report["maximum"] == 4
    trace = benchmark.ContactTrace()
    assert trace.summary()["wipe_samples"] == 0
    assert trace.summary()["contact_fraction"] is None


def test_recorded_nominal_hand_geometry_can_be_audited_without_physics():
    import mujoco
    from tasktol.simulation.robot import find_handles, set_home
    from tasktol.simulation.scenes import SceneManager
    from summarize_whiteboard_contact_limits import measure_hand_clearance

    model = load_scene_model("Whiteboard", "panda")
    data = mujoco.MjData(model)
    SceneManager(model, loaded_scene="Whiteboard").activate(data, "Whiteboard")
    handles = find_handles(model)
    set_home(model, data, handles)
    payload = dict(episode=dict(domain_randomization=dict(table_offset_m=[0., 0., 0.],
        object_layout=dict(placements=[]))), trajectory=[dict(time_s=0.,
        joint_state=dict(position_rad=data.qpos[handles.qpos_ids].tolist()),
        gripper_state=dict(finger_positions_m=data.qpos[handles.finger_qpos_ids].tolist()))])
    result = measure_hand_clearance(payload, 1., 1.1)
    assert result["samples"] == 1
    assert result["minimum_mm"] > 0
    assert result["penetration_samples"] == 0


def test_aggregates_keep_hand_interference_separate_from_ink_success():
    from summarize_whiteboard_contact_limits import aggregate

    record = dict(success=True, metrics={}, key="case", case=dict(seed=1),
        hand_clearance=dict(minimum_mm=-.7, penetration_samples=2))
    result = aggregate([record])
    assert result["success"] == 1
    assert result["hand_penetration_cases"] == 1
    assert result["min_hand_clearance_mm"] == -.7

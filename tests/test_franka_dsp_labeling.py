from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import label_franka_nominal_dsp as job


@pytest.mark.parametrize("options, expected", [
    ([], 32),
    (["--fixed-training-robot", "panda"], 16),
    (["--fixed-training-robot", "panda", "--extra", "7"], 7),
])
def test_default_search_budget(tmp_path, options, expected):
    argv = ["label", "--dataset", str(tmp_path), "--output", str(tmp_path / "out"), *options]
    with patch("sys.argv", argv), patch.object(job, "prepare_manifest", side_effect=StopIteration) as prepare:
        with pytest.raises(StopIteration):
            job.main()
    assert prepare.call_args.args[2] == expected


def test_terminal_return_is_not_an_extra_semantic_search():
    frames = [dict(subtask_index=i, phase=p) for i, p in
              [(0, 'pregrasp'), (0, 'postgrasp'), (1, 'pregrasp'),
               (1, 'postgrasp'), (2, 'pregrasp')]]
    before = deepcopy(frames)
    groups, aliases = job.split_recorded_subtasks(dict(trajectory=frames), 2)
    assert [len(g) for g in groups] == [2, 3]
    assert aliases == {'0': 0, '1': 1, '2': 1}
    assert frames == before
    assert groups[-1][-1] is frames[-1]
    with pytest.raises(ValueError, match='missing'):
        job.split_recorded_subtasks(dict(trajectory=frames[:1]), 2)


def sample():
    root = job.DEFAULT_DATASET / 'panda/cylinder_to_narrow_box/cylinder_to_narrow_box/episode_0000_seed_0'
    if not root.exists():
        pytest.skip('Local recorded dataset is unavailable')
    document = job.read(root/'trajectory.json')
    return root, document


def test_prepared_recorded_replay_never_invokes_planner_or_physics():
    from tasktol.tasks.planning.presets import PresetTaskExecutor
    from tasktol.counterfactual.runner import _setup_trial
    _, document = sample()
    spec = job.base_spec(dict(task='cylinder_to_narrow_box', seed=0), document)
    frames = tuple(document['trajectory'])
    masks = ((1, 1, 1), (1, 1, 1))
    spec = replace(job.stage_caps(spec, [0.]*12, masks), maximum_frames=3)
    with patch.object(PresetTaskExecutor, 'start', side_effect=AssertionError('Must not replan')), \
         patch('mujoco.mj_step', side_effect=AssertionError('No physics')):
        prepared = job.prepare_dataset_nominal_trial(spec, frames)
        result = job.run_counterfactual_trial(spec, prepared_nominal=prepared,
            dataset_nominal_frames=frames).as_dict()
    assert result['evaluation']['physics_steps'] == 0
    assert result['evaluation']['executed_frames'] == 3
    assert len(prepared.frames) == len(frames)
    assert prepared.metadata['active_scene_bodies'] == document['episode']['domain_randomization']['active_scene_bodies']
    assert prepared.metadata['table_offset_m'] == document['episode']['domain_randomization']['table_offset_m']


def test_recorded_variant_is_recovered_not_redrawn_from_an_unrestricted_scene():
    _, document = sample()
    spec = job.base_spec(dict(task='cylinder_to_narrow_box', seed=0), document)
    assert spec.scene_variant_index is not None
    bad = deepcopy(document)
    bad['episode']['domain_randomization']['active_scene_bodies'] = ['not_a_registered_variant']
    with pytest.raises(ValueError, match='variant'):
        job.variant_index(spec.scene, bad)


def test_duplicate_body_variants_preserve_pot_task_kind():
    root = job.DEFAULT_DATASET/'panda/close_handle_pot_lid/close_handle_pot_lid/episode_0000_seed_0'
    if not root.exists():
        pytest.skip('Local recorded dataset is unavailable')
    document = job.read(root/'trajectory.json')
    spec = job.base_spec(dict(task='close_handle_pot_lid', seed=0), document)
    from tasktol.tasks.catalog import pot_lid_task_variant_index
    assert spec.scene_variant_index == pot_lid_task_variant_index(spec.task)


def test_unchanged_search_design_and_policy():
    design = job.reduced_initial_design([0, 0, 30, 30, 0, 0], [0, 0, 0, 0, 30, 30])
    assert design['unique_initial_count'] == 8
    assert design['initial_caps_deg'][0] == [0.]*12
    assert design['initial_caps_deg'][1] == design['maximum_caps_deg']
    assert job.SEARCH_SOLUTION_LABEL_POLICY == 'speed_best_feasible_search_caps_v1'
    text = Path(job.__file__).read_text()
    assert 'mujoco.mj_step(' not in text
    assert 'solve_stage_relative_target(' not in text
    assert 'profile=\'dsp\'' in text


def test_input_hash_guard_covers_trajectory_and_both_videos(tmp_path):
    files = ('trajectory.json', 'main_rgb.mp4', 'wrist_rgb.mp4')
    for name in files:
        (tmp_path/name).write_bytes(name.encode())
    row = dict(episode=str(tmp_path), files_sha256={n: job.sha(tmp_path/n) for n in files})
    job.verify_base(row)
    (tmp_path/'wrist_rgb.mp4').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Immutable'):
        job.verify_base(row)


def test_whiteboard_exception_is_contact_only_and_does_not_change_other_tasks():
    base = dict(success=False, trajectory_complete=True, minimum_clearance_m=.002,
        observed_velocity_rad_s=.3, velocity_rad_s=None, clearance_pass=False,
        reason='robot_table_clearance')
    with patch.object(job, 'result_outcome', return_value=base):
        assert job.feedback({}) is base
        changed = job.feedback({}, 0., True)
        assert changed['success'] and changed['velocity_rad_s'] == .3
    for c in (0., -.001):
        with patch.object(job, 'result_outcome', return_value=dict(base, minimum_clearance_m=c)):
            assert not job.feedback({}, 0., True)['success']


def test_dsp_threshold_parameter_preserves_default_state_and_supports_contact_rule():
    torch = pytest.importorskip('torch')
    from literature_botorch_search import LiteratureJointSearch
    from tests.test_scbo_joint_search import row
    history = [row(0., .3, .003), row(30., .25, .002)]
    for r in history:
        r.update(success=True, velocity_rad_s=r['observed_velocity_rad_s'], clearance_pass=True)
    settings = dict(fit_maxiter=8, sobol_points=16, restarts=1, optimizer_maxiter=8)
    with pytest.raises(ValueError, match='feedback'):
        LiteratureJointSearch([30.]+[0.]*11, 19, history, **settings)
    search = LiteratureJointSearch([30.]+[0.]*11, 19, history, clearance_m=0., clearance_strict=True, **settings)
    assert search.state['configuration']['clearance_m'] == 0.
    assert search.state['configuration']['clearance_comparison'] == '>'
    restored = LiteratureJointSearch([30.]+[0.]*11, 19, history,
        state=deepcopy(search.state), clearance_m=0., clearance_strict=True, **settings)
    assert restored.state == search.state
    with pytest.raises(ValueError, match='feedback'):
        search._validate_rows([dict(history[0], minimum_clearance_m=0.)])

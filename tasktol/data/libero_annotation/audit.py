"""Read-only audit of authored-cap LIBERO annotations and their raw trials."""
from pathlib import Path
import argparse
import collections
import datetime
import math
import xml.etree.ElementTree as ET

import numpy as np

from .source import discover, read, sha, write, select_first_successful_per_task
from .segmentation import authored_tolerances


def audit_batch(output):
    output = Path(output).resolve()
    request = read(output / 'annotation_request.json')
    expected_episodes = request['planned_episodes']
    expected_extra = request['extra_queries_per_subtask']
    assert expected_episodes > 0 and expected_extra >= 0
    assert not request['preflight']
    assert sha(request['mask_table']) == request['mask_table_sha256']
    assert sha(request['source_index']) == request['source_index_sha256']
    for name, digest in request['code_sha256'].items():
        assert sha(name) == digest, name
    selection = read(output / 'selection.json')
    assert len(selection['sources']) == expected_episodes
    expected = {(x['suite'], x['task_id'], x['demo']) for x in selection['sources']}
    assert len(expected) == expected_episodes
    assert expected == {(x['suite'], x['task_id'], x['demo']) for x in request['sources']}
    counts = collections.Counter((s, t) for s, t, d in expected)
    if expected_episodes == 200 and request['selection'].startswith('first successful'):
        assert len(counts) == 40 and set(counts.values()) == {5}
    summary = read(output / 'annotation_summary.json')
    assert summary['processing_complete'] and summary['processed'] == expected_episodes and summary['adapter_errors'] == 0
    table = read(request['mask_table'])
    results = []
    trial_count = 0
    for source in selection['sources']:
        folder = output / source['suite'] / f"task_{source['task_id']:02d}" / source['demo']
        prepared = read(folder / 'prepared_input.json')
        status = read(folder / 'annotation_status.json')
        assert status['complete'] and status['extra'] == expected_extra and not status['preflight']
        relative = prepared['provenance']['adapter'] == 'libero_robot_table_dsp_relative_clearance_v3'
        assert relative or prepared['provenance']['adapter'] == 'libero_robot_table_dsp_authored_caps_v2'
        if relative:
            assert prepared['provenance']['clearance_policy'] == request['clearance_policy']
        assert prepared['provenance']['mask_table_sha256'] == request['mask_table_sha256']
        for name, digest in prepared['provenance']['input_sha256'].items():
            if name != 'source_xml_sha256':
                assert sha(name) == digest, name
        for name, digest in prepared['provenance']['source_code_sha256'].items():
            assert sha(name) == digest, name
        for name, digest in prepared['metadata']['asset_sha256'].items():
            assert sha(name) == digest, name
        xml = ET.fromstring(prepared['metadata']['robot_xml'])
        bodies = [b.get('name', '') for b in xml.iter('body')]
        assert all(n == 'work_surface' or n.startswith(('robot0_', 'gripper0_')) for n in bodies)
        frames = prepared['frames']
        assert len(frames) == source['frames']
        assert all(f['source_frame_index'] == i and abs(f['time_s'] - i / 20) < 1e-10 for i, f in enumerate(frames))
        if status['status'] == 'baseline_unavailable':
            assert relative and not (folder / 'tolerance_labels.json').exists()
            zero = Path(status['zero_trial'])
            assert sha(zero) == status['zero_trial_sha256']
            e = read(zero)['result']['evaluation']
            assert e['physics_steps'] == 0
            assert not (e['trajectory_complete'] and e.get('kinematic_feasible_without_table'))
            results.append(dict(suite=source['suite'], task_id=source['task_id'], demo=source['demo'],
                                status='baseline_unavailable', zero_trial_sha256=status['zero_trial_sha256']))
            continue
        if relative:
            baseline = read(folder / 'zero_baseline.json')
            assert baseline['complete'] and baseline['frame_count'] == len(frames)
            assert baseline['replayed_frames'] == len(frames)
            assert sorted(i for b in baseline['subtasks'] for i in b['policy']['source_frame_indices']) == list(range(len(frames)))
            assert sha(folder / 'zero_baseline.json') == status['zero_baseline_sha256']
        authored = authored_tolerances(table, source['suite'], source['task_id'])
        chosen = []
        hashes = {}
        for index, subtask in enumerate(prepared['subtasks']):
            mapping = prepared['provenance']['source_segmentation'][index]
            a = authored[mapping['authored_subtask_index']]
            stages = []
            for phase, source_phase in [('APP', 'pregrasp'), ('EXEC', 'postgrasp')]:
                present = any(f['subtask_index'] == index and f['phase'] == source_phase for f in frames)
                cap = list(a[phase]) if present else [0.] * 3
                assert subtask[phase + '_caps_deg'] == cap
                assert subtask[phase + '_mask'] == [int(v > 0) for v in cap]
                stages.append(cap)
            maximum = np.repeat(stages, 2, axis=1).ravel()
            path = folder / f'subtask_{index:02d}' / 'annotation.json'
            annotation = read(path)
            assert annotation['complete']
            observations = annotation['observations']
            if np.any(maximum):
                assert annotation['design']['maximum_caps_deg'] == maximum.tolist()
                assert annotation['additional_queries'] == expected_extra
                assert len(observations) == annotation['design']['unique_initial_count'] + expected_extra
                assert annotation['clearance_m'] == (0. if relative else .005) and not annotation['clearance_strict']
            else:
                assert len(observations) == 1 and annotation['strict_authored_task']
            for row in observations:
                point = np.asarray(row['actual_pre_caps_deg'] + row['actual_post_caps_deg'])
                assert point.shape == (12,) and np.isfinite(point).all()
                assert np.all(point >= 0) and np.all(point <= maximum)
                trial = Path(row['raw_trial_path'])
                assert sha(trial) == row['raw_trial_sha256']
                raw = read(trial)
                assert raw['point'] == point.tolist()
                e = raw['result']['evaluation']
                spec = raw['result']['spec']
                assert e['physics_steps'] == 0 and e['control_rate_hz'] == 20
                assert not e['task_interaction'] and not e['objects_considered']
                assert set(e['collision_scope']) == {'robot_self', 'robot_table'}
                assert spec['execution_mode'] == 'kinematic' and spec['ipopt_max_iterations'] == 20
                assert spec['sqp_loss_weights'] == [1., 0., 10.]
                negative = np.asarray(spec['sqp_stage_negative_limits_deg']).ravel()
                positive = np.asarray(spec['sqp_stage_positive_limits_deg']).ravel()
                np.testing.assert_array_equal(negative, point[::2])
                np.testing.assert_array_equal(positive, point[1::2])
                if 'zero_tolerance_nominal_reference' in e:
                    mask = np.asarray(spec['sqp_stage_rotation_masks'], dtype=bool).ravel()
                    expected_nominal = not np.any(mask & ((negative > 0) | (positive > 0)))
                    assert e['zero_tolerance_nominal_reference'] == expected_nominal
                    assert e['stage_handoff_policy'] == (
                        'nominal_without_stage_offset' if expected_nominal else 'inherit_accepted_handoff')
                complete = bool(e['trajectory_complete'] and e['kinematic_feasible_without_table'])
                assert row['trajectory_complete'] == complete
                if complete:
                    clearance = e['robot_table_clearance']['distribution']['minimum_m']
                    speed = raw['result']['trajectory_kinematics']['mean_joint_velocity_rad_s']
                    assert math.isfinite(clearance) and math.isfinite(speed)
                    if relative:
                        policy = annotation['clearance_policy']
                        zero_path = Path(annotation['zero_baseline_trial'])
                        assert sha(zero_path) == annotation['zero_baseline_trial_sha256']
                        zero = read(zero_path)['result']
                        z = zero['evaluation']
                        assert z['trajectory_complete'] and z['kinematic_feasible_without_table']
                        assert not any(read(zero_path)['point'])
                        base_samples = z['robot_table_clearance']['samples']
                        samples = e['robot_table_clearance']['samples']
                        indices = [f['source_frame_index'] for f in frames if f['subtask_index'] == index]
                        assert policy == baseline['subtasks'][index]['policy']
                        assert policy['source_frame_indices'] == indices
                        assert policy['minimum_m'] == .005
                        assert policy['epsilon_m'] == request['clearance_policy']['epsilon_m']
                        assert [s['frame_index'] for s in samples] == list(range(len(indices)))
                        assert [s['frame_index'] for s in base_samples] == list(range(len(indices)))
                        c0 = [s['distance_m'] for s in base_samples]
                        required = [min(.005, value) for value in c0]
                        assert policy['baseline_clearance_m'] == c0
                        assert policy['required_clearance_m'] == required
                        margins = [s['distance_m']-r for s, r in zip(samples, required, strict=True)]
                        assert min(s['distance_m'] for s in samples) == clearance
                        g = min(margins)
                        assert row['baseline_relative_g_m'] == g
                        assert row['clearance_margin_m'] == g + policy['epsilon_m']
                        assert row['success'] == (g >= -policy['epsilon_m'])
                        assert row['minimum_clearance_m'] == clearance
                        if not any(point):
                            assert read(trial)['result'] == zero
                    else:
                        assert row['success'] == (clearance >= .005)
                    assert row['observed_velocity_rad_s'] == speed
                else:
                    assert not row['success'] and row['velocity_rad_s'] is None
                hashes[str(trial)] = row['raw_trial_sha256']
                trial_count += 1
            feasible = [x for x in observations if x['success']]
            best = min(feasible, key=lambda x: (x['velocity_rad_s'], x.get('index', 0))) if feasible else None
            assert annotation['best'] == best
            chosen.append(best)
        found = all(x is not None for x in chosen)
        assert (status['status'] == 'labeled') == found
        label_path = folder / 'tolerance_labels.json'
        if found:
            labels = read(label_path)
            assert len(labels['frames']) == len(frames)
            for f, label in zip(frames, labels['frames'], strict=True):
                best = chosen[f['subtask_index']]
                degrees = best['actual_pre_caps_deg'] if f['phase'] == 'pregrasp' else best['actual_post_caps_deg'] if f['phase'] == 'postgrasp' else [0.] * 6
                assert label['source_frame_index'] == f['source_frame_index'] and label['time_s'] == f['time_s']
                np.testing.assert_allclose(label['rotation_tolerance_rad'], np.deg2rad(degrees), atol=1e-14, rtol=0)
        else:
            assert status['status'] == 'no_feasible_label' and not label_path.exists()
        results.append(dict(suite=source['suite'], task_id=source['task_id'], demo=source['demo'], status=status['status'],
            source_episode_index=source['episode_index'], frames=len(frames),
            annotation_status_sha256=sha(folder / 'annotation_status.json'), prepared_input_sha256=sha(folder / 'prepared_input.json'),
            labels_sha256=sha(label_path) if found else None, raw_trial_sha256=hashes))
        write(output / 'independent_audit_state.json', dict(stage='auditing', checked_episodes=len(results), expected_episodes=expected_episodes))
    result = dict(complete=True, checked_at=datetime.datetime.now().astimezone().isoformat(), episodes=expected_episodes,
        labeled=sum(x['status'] == 'labeled' for x in results), no_feasible_label=sum(x['status'] == 'no_feasible_label' for x in results),
        baseline_unavailable=sum(x['status'] == 'baseline_unavailable' for x in results),
        adapter_errors=0, raw_trials=trial_count, authored_caps_verified=True, original_sources_unchanged=True,
        zero_physics_verified=True, no_task_objects_verified=True, per_frame_labels_verified=True, results=results)
    write(output / 'annotation_independent_final_audit.json', result)
    write(output / 'independent_audit_state.json', dict(stage='complete', episodes=expected_episodes, labeled=result['labeled'], no_feasible_label=result['no_feasible_label']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit_batch(args.output)
    print({k: v for k, v in result.items() if k != 'results'}, flush=True)


if __name__ == '__main__':
    main()

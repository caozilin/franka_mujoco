"""Physical invariants and reproducible edge cases for the drift experiment."""
import numpy as np
import pytest

from benchmark_passive_frame_drift import (
    acute_vertical_angle_deg,
    analyze_trace,
    endpoint_heading_bound_deg,
    frame_yaw_delta,
    passive_transport,
    reexpress,
    witness_nominals,
)
from tasktol.geometry import (
    rotation_from_tolerance_coordinates,
    rotation_matrix,
    rotation_tolerance_coordinates,
    rotation_vector,
)
from tasktol.tolerance.frame import box_tolerance_frame


def test_nominal_motion_with_unchanged_heading_cannot_change_release():
    old = np.eye(3)
    new = rotation_matrix(np.radians((20., 0., 0.)))
    release = np.radians((12., -17., 23.))
    changed, _ = passive_transport(old, new, release)
    np.testing.assert_allclose(changed, release, atol=1.e-12)


def test_transport_preserves_physical_residual_but_mixes_specific_axis():
    old = np.eye(3)
    new = rotation_matrix(np.radians((0., 0., 10.)))
    release = np.radians((0., 30., 0.))
    changed, residual = passive_transport(old, new, release)
    frame = box_tolerance_frame(old)
    accepted = rotation_from_tolerance_coordinates(old, frame, release)
    np.testing.assert_allclose(residual, accepted @ old.T, atol=1.e-12)
    assert abs(np.degrees(changed[0])) > 5.
    assert abs(np.degrees(changed[2])) > .1  # XYZ composition couples yaw too.


@pytest.mark.parametrize('theta', [90., 45., 5., 1., .001])
@pytest.mark.parametrize('step', [.1, 4.5, 9.])
def test_heading_bound_has_a_realizable_so3_witness(theta, step):
    bound = endpoint_heading_bound_deg(theta, step)
    old, new = witness_nominals(theta, bound)
    motion = np.degrees(np.linalg.norm(rotation_vector(new @ old.T)))
    assert motion <= step + 1.e-8
    np.testing.assert_allclose(acute_vertical_angle_deg(np.array([old, new])), theta, atol=1.e-8)
    measured = abs(np.degrees(frame_yaw_delta(box_tolerance_frame(old), box_tolerance_frame(new))))
    assert measured == pytest.approx(bound, abs=1.e-7)


def test_vectorized_chart_matches_production_at_large_releases():
    releases = np.radians(((0., 30., 0.), (30., -30., 30.), (0., 90., 0.)))
    yaw = np.radians(37.)
    old = np.eye(3)
    new = rotation_matrix(np.array([0., 0., yaw]))
    expected = []
    for release in releases:
        spatial = rotation_from_tolerance_coordinates(old, old, release)
        expected.append(rotation_tolerance_coordinates(spatial, old, new))
    np.testing.assert_allclose(reexpress(releases, yaw), expected, atol=1.e-12)


def test_vertical_heading_fallback_is_discontinuous():
    old, _ = witness_nominals(1.e-8, 0.)
    new, _ = witness_nominals(1.e-5, 0.)
    motion = np.degrees(np.linalg.norm(rotation_vector(new @ old.T)))
    heading = abs(np.degrees(frame_yaw_delta(box_tolerance_frame(old), box_tolerance_frame(new))))
    assert motion < 1.e-4
    assert heading == pytest.approx(90.)


def test_trace_excludes_semantic_rebases_and_rejected_source_frames(tmp_path):
    folder = tmp_path / 'task' / 'seed_00'
    folder.mkdir(parents=True)
    path = folder / 'trace.npz'
    np.savez(path, nominal=np.repeat(np.eye(3)[None], 5, axis=0),
             release=np.zeros((5, 3)), mask=np.ones((5, 3), dtype=bool),
             phase=np.array(['pregrasp'] * 4 + ['postgrasp']),
             subtask=np.array([0, 0, 1, 1, 1]),
             publishable=np.array([True, True, False, True, True]))
    result = analyze_trace(path)
    assert result['lags']['1']['pairs'] == 1
    assert result['lags']['2']['pairs'] == 0
    assert result['lags']['1']['max_actual']['actual_max_axis_change_deg'] == 0.


def test_continuous_drift_bound_covers_dense_chart_samples():
    from benchmark_passive_frame_drift import (
        coordinate_drift_bound_deg, delta_deg, release_grid,
    )
    grid = release_grid((True, True, True), points=11)
    for heading in (.01, 4.5, 30., 90., 180.):
        measured = np.max(np.abs(delta_deg(reexpress(grid, np.radians(heading)), grid)))
        assert measured <= coordinate_drift_bound_deg(heading) + 1.e-10

from __future__ import annotations

import numpy as np

from benchmark_geometry_metric_diagnostics import (
    _objective_settings,
    _rankdata,
    _release_statistics,
    _rms_derivatives,
    _spearman,
)
from tasktol.benchmark.metrics import EvaluationRecorder


def test_conditioning_profile_uses_new_safeguard_not_legacy_sigma_min() -> None:
    settings = _objective_settings(
        "delta_q_conditioning", 1.0, 0.2, 0.3, 1.0,
    )
    assert settings.squared_delta_q_weight == 1.0
    assert settings.squared_acceleration_weight == 0.2
    assert settings.sigma_min_weight == 0.0
    assert settings.conditioning.enabled
    assert settings.conditioning.weight == 0.3


def test_legacy_sigma_min_profile_remains_explicit() -> None:
    settings = _objective_settings(
        "delta_q_sigma_min", 1.0, 0.0, 0.3, 1.0,
    )
    assert settings.sigma_min_weight == 0.3
    assert not settings.conditioning.enabled


def test_spearman_uses_average_tie_ranks() -> None:
    np.testing.assert_allclose(_rankdata(np.array((2.0, 1.0, 2.0))), (2.5, 1.0, 2.5))
    assert np.isclose(
        _spearman(np.array((1.0, 2.0, 3.0)), np.array((3.0, 2.0, 1.0))),
        -1.0,
    )


def test_derivative_rms_is_not_mean_norm() -> None:
    trace = np.array(((0.0, 0.0, 0.0), (1.0, 3.0, 4.0)))
    result = _rms_derivatives(trace)
    assert np.isclose(result["joint_acceleration_rms_rad_s2"], 3.0 / np.sqrt(2.0))
    assert np.isclose(result["joint_jerk_rms_rad_s3"], 4.0 / np.sqrt(2.0))


def test_evaluation_recorder_exposes_latest_derivative_norms() -> None:
    recorder = EvaluationRecorder()
    recorder.start()
    common = (np.zeros(3), np.eye(3), np.zeros(3), np.eye(3))
    recorder.sample(*common, np.zeros(2), 0.5, 0.1, commanded=True)
    recorder.sample(*common, np.array((0.1, 0.0)), 0.5, 0.1, commanded=True)
    assert np.isclose(recorder.last_acceleration_norm, 10.0)
    assert np.isclose(recorder.last_jerk_norm, 100.0)


def test_release_statistics_preserve_axes_and_avoid_signed_cancellation() -> None:
    frames = [
        {"phase": "pregrasp", "tolerance": {
            "optimizer_release_error_rad": np.radians((1.0, -2.0, 0.0)),
        }},
        {"phase": "pregrasp", "tolerance": {
            "optimizer_release_error_rad": np.radians((-3.0, 4.0, 0.0)),
        }},
        {"phase": "postgrasp", "tolerance": {
            "optimizer_release_error_rad": np.radians((0.0, 0.0, 5.0)),
        }},
    ]
    result = _release_statistics(frames)
    np.testing.assert_allclose(
        result["pregrasp"]["cumulative_absolute_deg_xyz"],
        (4.0, 6.0, 0.0),
    )
    np.testing.assert_allclose(
        result["pregrasp"]["final_signed_deg_xyz"],
        (-3.0, 4.0, 0.0),
    )

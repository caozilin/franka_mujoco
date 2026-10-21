from __future__ import annotations

import numpy as np
import mujoco
from types import SimpleNamespace

from benchmark_geometry_metric_diagnostics import (
    _objective_settings,
    _minimum_sigma_min_summary,
    _rankdata,
    _release_statistics,
    _subtask_release_statistics,
    _rms_derivatives,
    _spearman,
)
from tasktol.benchmark.metrics import (
    EvaluationRecorder,
    MultiRateEvaluationRecorder,
)
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig
from tasktol.simulation.robot import RobotHandles


def test_directional_oracle_bounds_are_validated_and_exclusive(tmp_path) -> None:
    bounds = (
        (0.0, 0.1, 0.2, 0.0, 0.0, 0.0),
        (0.3, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
    config = BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "valid",
        width=64,
        height=48,
        oracle_stage_tolerance_bounds_rad=bounds,
    )
    assert config.oracle_stage_tolerance_bounds_rad == bounds
    with np.testing.assert_raises_regex(ValueError, "mutually exclusive"):
        BenchmarkEnvironmentConfig(
            output_dir=tmp_path / "invalid",
            width=64,
            height=48,
            oracle_tolerance_limit_rad=0.1,
            oracle_stage_tolerance_bounds_rad=bounds,
        )


def test_conditioning_profile_is_suspended() -> None:
    with np.testing.assert_raises_regex(ValueError, r"w_c.*suspended"):
        _objective_settings("delta_q_conditioning", 1.0, 0.3, 1.0)
    settings = _objective_settings(
        "delta_q_conditioning", 1.0, 0.0, 1.0,
    )
    assert settings.squared_delta_q_weight == 1.0
    assert settings.sigma_min_weight == 0.0
    assert not settings.conditioning.enabled
    assert settings.conditioning.weight == 0.0


def test_legacy_sigma_min_profile_remains_explicit() -> None:
    settings = _objective_settings(
        "delta_q_sigma_min", 1.0, 0.3, 1.0,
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
    trace = np.array((
        (0.0, np.nan, np.nan),
        (1.0, 3.0, np.nan),
        (2.0, 4.0, 5.0),
    ))
    result = _rms_derivatives(trace)
    assert result["samples"] == 3
    assert result["acceleration_samples"] == 2
    assert result["jerk_samples"] == 1
    assert np.isclose(
        result["joint_acceleration_rms_rad_s2"], np.sqrt(12.5),
    )
    assert np.isclose(result["joint_jerk_rms_rad_s3"], 5.0)


def test_evaluation_recorder_exposes_latest_derivative_norms() -> None:
    recorder = EvaluationRecorder()
    recorder.start()
    common = (np.zeros(3), np.eye(3), np.zeros(3), np.eye(3))
    recorder.sample(*common, np.zeros(2), 0.5, 0.1, commanded=True)
    recorder.sample(*common, np.array((0.1, 0.0)), 0.5, 0.1, commanded=True)
    assert np.isnan(recorder.last_acceleration_norm)
    assert np.isnan(recorder.last_jerk_norm)
    recorder.sample(*common, np.array((0.3, 0.0)), 0.5, 0.1, commanded=True)
    assert np.isclose(recorder.last_acceleration_norm, 10.0)
    assert np.isnan(recorder.last_jerk_norm)
    recorder.sample(*common, np.array((0.7, 0.0)), 0.5, 0.1, commanded=True)
    assert np.isclose(recorder.last_acceleration_norm, 20.0)
    assert np.isclose(recorder.last_jerk_norm, 100.0)
    assert np.isclose(recorder.summary.mean_joint_acceleration_rad_s2, 15.0)
    assert np.isclose(recorder.summary.mean_joint_jerk_rad_s3, 100.0)
    assert recorder.summary.joint_acceleration_samples == 2
    assert recorder.summary.joint_jerk_samples == 1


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
    assert result["pregrasp"]["direction_order"] == [
        "Rx-", "Rx+", "Ry-", "Ry+", "Rz-", "Rz+",
    ]
    np.testing.assert_allclose(
        result["pregrasp"]["cumulative_directional_deg"],
        (3.0, 1.0, 2.0, 4.0, 0.0, 0.0),
    )
    np.testing.assert_allclose(
        result["pregrasp"]["peak_directional_deg"],
        (3.0, 1.0, 2.0, 4.0, 0.0, 0.0),
    )


def test_subtask_release_statistics_do_not_merge_or_zero_fill_missing_pre() -> None:
    from tasktol.tasks.catalog import ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK
    frames = [
        {"subtask_index": 0, "phase": "pregrasp", "tolerance": {
            "optimizer_release_error_rad": np.radians((0, 20, 0)), "ranged_axes": [False, True, False],
        }},
        {"subtask_index": 0, "phase": "grasp", "tolerance": {}},
        {"subtask_index": 1, "phase": "pregrasp", "tolerance": {
            "optimizer_release_error_rad": np.radians((10, 0, 0)), "ranged_axes": [True, False, False],
        }},
    ]
    rows = _subtask_release_statistics(frames, ROUND_HANDLE_POT_PEAR_SEQUENCE_TASK)
    assert len(rows) == 3
    np.testing.assert_allclose(rows[0]["release_statistics"]["pregrasp"]["peak_directional_deg"], [0, 0, 0, 20, 0, 0])
    np.testing.assert_allclose(rows[1]["release_statistics"]["pregrasp"]["peak_directional_deg"], [0, 10, 0, 0, 0, 0])
    assert rows[0]["completed_stages"]["pregrasp"]
    assert not rows[1]["completed_stages"]["pregrasp"]
    assert rows[2]["observed"] is False
    assert rows[2]["release_statistics"] is None


def test_multirate_evaluator_records_minimum_for_optimized_waypoint_only() -> None:
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body name="link0">
          <joint name="j0" type="hinge" axis="0 0 1"/>
          <geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>
          <body name="link1" pos="0 0 0.1">
            <joint name="j1" type="hinge" axis="0 1 0"/>
            <geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>
            <body name="link2" pos="0 0 0.1">
              <joint name="j2" type="hinge" axis="1 0 0"/>
              <geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>
              <body name="link3" pos="0 0 0.1">
                <joint name="j3" type="hinge" axis="0 1 0"/>
                <geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>
                <body name="link4" pos="0 0 0.1">
                  <joint name="j4" type="hinge" axis="1 0 0"/>
                  <geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>
                  <body name="link5" pos="0 0 0.1">
                    <joint name="j5" type="hinge" axis="0 1 0"/>
                    <geom type="capsule" size="0.01" fromto="0 0 0 0 0 0.1" mass="0.1"/>
                    <site name="ee" pos="0 0 0.1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    indices = np.arange(6)
    handles = RobotHandles(
        spec=SimpleNamespace(joint_velocity_limits=np.ones(6)),
        joint_ids=indices,
        qpos_ids=indices,
        dof_ids=indices,
        actuator_ids=np.array([], dtype=int),
        gripper_id=-1,
        ee_site_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee"),
        finger_joint_ids=np.array([], dtype=int),
        finger_qpos_ids=np.array([], dtype=int),
        link_body_ids=np.array([], dtype=int),
        joint_lower=np.full(6, -np.pi),
        joint_upper=np.full(6, np.pi),
    )
    recorder = MultiRateEvaluationRecorder(model, handles, 0.1)
    recorder.start()
    position = data.site_xpos[handles.ee_site_id].copy()
    rotation = data.site_xmat[handles.ee_site_id].reshape(3, 3).copy()
    recorder.begin_control_interval(
        position, rotation, position, rotation, np.zeros(6), interval_index=0,
    )
    summary = recorder.sample_physics(data, 1.0, commanded=True)

    minimum = summary.optimized_10hz.minimum_sigma_min_full
    assert minimum is not None and np.isfinite(minimum)
    normalized = summary.optimized_10hz.minimum_sigma_min_velocity_normalized
    assert normalized is not None and np.isfinite(normalized)
    assert summary.optimized_10hz.sigma_min_normalization == "velocity_capability_v1"
    assert summary.actual_1khz.minimum_sigma_min_full is None
    assert summary.actual_1khz.minimum_sigma_min_velocity_normalized is None


def test_minimum_sigma_summary_uses_seed_paired_changes() -> None:
    def condition(value: float) -> dict[str, object]:
        return {"jacobian": {"minimum_sigma_min_full": value}}

    episodes = [
        {"conditions": {"strict": condition(0.1), "release_30deg": condition(0.2)}},
        {"conditions": {"strict": condition(0.2), "release_30deg": condition(0.1)}},
    ]
    summary = _minimum_sigma_min_summary(episodes)

    assert np.isclose(summary["strict_mean"], 0.15)
    assert np.isclose(summary["release_30deg_mean"], 0.15)
    assert np.isclose(summary["mean_seed_paired_change_percent"], 25.0)
    assert np.isclose(summary["median_seed_paired_change_percent"], 25.0)
    assert summary["improved_seed_count"] == 1
    assert summary["seeds"] == 2

import pytest

from render_coupled_pre_grid_interactive import load_nominal_metrics, metric_values, panel


def test_xy_are_actual_caps_and_mesh_never_bridges_failed_cells():
    points = [{"grid_index": [i, j], "pre_bounds_deg": [0, 0, 20-j*2, 0, 26-i*2, 0],
               "velocity_change_rad_s": 0.01*(i+j), "mean_joint_velocity_rad_s": 0.2+0.01*(i+j),
               "success": True, "termination_reason": "success"}
              for i in range(2) for j in range(2)]
    source = {"direction_indices": [4, 2], "directions": ["Rz-", "Ry-"],
              "points": points, "grid_shape": [2, 2], "initial_pre_bounds_deg": [0, 0, 21, 0, 26.14, 0],
              "post_bounds_deg": [0, 0, 0, 0, 30, 30], "nominal_velocity_rad_s": 0.25}
    nominal = {"velocity": 0.25, "acceleration": 1, "manipulability": 0.1, "sigma_min": 0.02}
    for i, point in enumerate(points):
        point["rollout"] = {"trajectory_metric_domains": {"optimized_10hz": {
            "mean_joint_movement_rad": point["mean_joint_velocity_rad_s"]*0.1,
            "mean_joint_acceleration_rad_s2": 1+i, "mean_joint_jerk_rad_s3": 10+i,
            "mean_manipulability": 0.1+i*0.01, "minimum_sigma_min_full": 0.02+i*0.005}}}
    result = panel(source, "test", nominal)
    assert result["points"][0]["x"] == 26
    assert result["points"][0]["y"] == 20
    assert len(result["mesh"]["i"]) == 2
    assert result["best"]["x"] == 26
    assert len(result["metrics"]) == 4
    assert [m["label"] for m in result["metrics"]] == ["速度", "加速度", "mY", "σmin"]
    assert result["metrics"][0]["points"][0]["z"] == pytest.approx(-0.05)
    assert result["metrics"][0]["points"][0]["relative"] == pytest.approx(-20)
    assert result["metrics"][3]["best"]["index"] == [1, 1]
    assert result["metrics"][2]["best"]["index"] == [1, 1]
    assert result["metrics"][3]["points"][1]["z"] == pytest.approx(0.005)
    assert result["metrics"][3]["points"][1]["relative"] == pytest.approx(25)
    points[0]["success"] = False
    points[0]["termination_reason"] = "optimizer_failure"
    points[0]["velocity_change_rad_s"] = -999
    points[0].pop("rollout")  # Failed solves must not even read diagnostic metrics.
    result = panel(source, "test", nominal)
    assert not result["mesh"]["i"]
    assert result["points"][0]["z"] is None
    assert result["points"][0]["v"] is None
    assert result["points"][0]["reason"] == "optimizer_failure"
    assert result["best"]["z"] != -999
    assert points[0]["velocity_change_rad_s"] == -999  # Preserve the raw diagnostic.
    assert all(len(metric["points"]) == 3 for metric in result["metrics"])
    points.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        panel(source, "test", nominal)


def test_nominal_metrics_require_successful_matching_zero_tolerance_record(tmp_path):
    import json

    trials = tmp_path / "trials"
    trials.mkdir()
    record = {"bounds_deg": [[0]*6, [0]*6], "success": True, "optimizer_rejected_frames": 0,
              "trajectory_metric_domains": {"optimized_10hz": {
                  "mean_joint_movement_rad": 0.025, "mean_joint_acceleration_rad_s2": 1,
                  "mean_joint_jerk_rad_s3": 10, "mean_manipulability": 0.1,
                  "minimum_sigma_min_full": 0.02}}}
    path = trials / "trial_0000.json"
    path.write_text(json.dumps(record))
    config = {"source_config": {"custom_layout_path": str(tmp_path / "layout.json")},
              "nominal_velocity_rad_s": 0.25}
    assert load_nominal_metrics(config)["velocity"] == pytest.approx(0.25)
    config["nominal_velocity_rad_s"] = 1
    with pytest.raises(ValueError, match="do not match"):
        load_nominal_metrics(config)
    record["optimizer_rejected_frames"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="successful"):
        load_nominal_metrics(config)


def test_missing_sigma_min_cannot_be_substituted_by_jerk():
    result = {"trajectory_metric_domains": {"optimized_10hz": {
        "mean_joint_movement_rad": 0.025, "mean_joint_acceleration_rad_s2": 1,
        "mean_manipulability": 0.1, "mean_joint_jerk_rad_s3": 99,
        "minimum_sigma_min_full": None}}}
    with pytest.raises(ValueError, match="Missing recorded metric: σmin"):
        metric_values(result)

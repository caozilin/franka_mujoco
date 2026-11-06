from tasktol.benchmark.metrics import EvaluationSummary, standard_kinematic_metrics
from benchmark_realtime_block import write_report


def test_standard_metrics_convert_movement_to_speed_and_keep_trajectory_minimum():
    summary = EvaluationSummary(
        mean_joint_movement_rad=0.025,
        mean_joint_acceleration_rad_s2=1.5,
        mean_manipulability=0.042,
        minimum_sigma_min_full=0.012,
        minimum_sigma_min_velocity_normalized=0.12,
    )
    result = standard_kinematic_metrics(summary)
    assert list(result) == ['velocity_rad_s', 'acceleration_rad_s2', 'mY', 'sigma_min']
    assert result == dict(velocity_rad_s=0.25, acceleration_rad_s2=1.5, mY=0.042, sigma_min=0.12)


def test_standard_metrics_preserve_missing_sigma_min():
    assert standard_kinematic_metrics(EvaluationSummary())['sigma_min'] is None
    assert standard_kinematic_metrics(EvaluationSummary(minimum_sigma_min_full=.12))['sigma_min'] is None


def test_report_first_table_contains_exactly_the_four_standard_metrics(tmp_path):
    result = dict(
        standard_metrics=standard_kinematic_metrics(EvaluationSummary(
            mean_joint_movement_rad=0.025, mean_joint_acceleration_rad_s2=1.5,
            mean_manipulability=0.042, minimum_sigma_min_full=0.012,
        )),
        task_success=True, optimizer_rejected_frames=0,
        optimizer_elapsed_ms={'mean': 4.5},
    )
    write_report(tmp_path, {'single': result, 'block_h10': result})
    text = (tmp_path / 'report.md').read_text()
    primary = text.split('## 四个标准指标')[1].split('## 执行信息')[0]
    rows = [line.split('|')[1].strip() for line in primary.splitlines() if line.startswith('| ')][1:]
    assert rows == ['速度（rad/s）', '加速度（rad/s²）', 'mY', 'σmin（全轨迹最小值）']
    assert '0.250000' in primary


def test_report_labels_stage_endpoint_coordinates(tmp_path):
    result = dict(standard_metrics=standard_kinematic_metrics(EvaluationSummary()),
                  task_success=True, optimizer_rejected_frames=0, optimizer_elapsed_ms={'mean': 1.0})
    write_report(tmp_path, {'single': result}, {
        'task': 'geometry_region_cylinder_lying', 'seed': 11,
        'tolerance_frame_mode': 'stage_endpoint',
        'solver_budget': {'max_iterations': 100, 'max_cpu_time_s': 0.95},
    })
    text = (tmp_path / 'report.md').read_text()
    assert text.startswith('# 阶段目标坐标系 Block 对比')
    assert '实时名义坐标系' not in text
    assert '100 次迭代、950 ms' in text

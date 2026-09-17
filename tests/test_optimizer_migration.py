from __future__ import annotations

import pytest

from tasktol.benchmark.environment import BenchmarkEnvironmentConfig
from tasktol.benchmark.optimizer_migration_runner import (
    OptimizerMigrationConfig,
    _objective_settings,
    geometry_training_tasks,
)
from tasktol.counterfactual.runner import CounterfactualTrialSpec
from tasktol.data.collector import CollectionConfig


def test_builtin_optimizer_migration_suite_contains_all_geometry_tasks() -> None:
    tasks = geometry_training_tasks(OptimizerMigrationConfig())
    assert len(tasks) == 15
    assert len({task.directory.name for task in tasks}) == 15
    assert "geometry_plate_ball" in {task.directory.name for task in tasks}
    assert "box_to_narrow_box" in {task.directory.name for task in tasks}


def test_optimizer_migration_suite_can_select_tasks_and_boundary() -> None:
    config = OptimizerMigrationConfig(
        task_names=("geometry_plate_ball",),
        workspace_boundary_factor=0.95,
    )
    tasks = geometry_training_tasks(config)
    assert [task.directory.name for task in tasks] == ["geometry_plate_ball"]


def test_optimizer_migration_builds_requested_new_loss() -> None:
    config = OptimizerMigrationConfig(
        loss_profile="delta_q_squared_conditioning_safeguard",
        loss_weights=(1.0, 1.0, 1.0),
    )
    settings = _objective_settings(config)
    assert settings.squared_delta_q_weight == 1.0
    assert settings.squared_acceleration_weight == 1.0
    assert settings.conditioning.enabled
    assert settings.conditioning.weight == 1.0


def test_optimizer_migration_accepts_uniform_mask_limit() -> None:
    assert OptimizerMigrationConfig(
        tolerance_mode="dataset-oracle",
        tolerance_limit_deg=30.0,
    ).tolerance_limit_deg == 30.0


def test_all_shared_backend_configs_retain_explicit_legacy_and_ipopt_modes(
    tmp_path,
) -> None:
    assert BenchmarkEnvironmentConfig(
        output_dir=tmp_path / "ipopt", controller_mode="ipopt",
    ).controller_mode == "ipopt"
    assert CollectionConfig(
        output_dir=tmp_path / "dataset", optimizer_backend="ipopt",
    ).optimizer_backend == "ipopt"
    assert CounterfactualTrialSpec(sqp_backend="ipopt").sqp_backend == "ipopt"

    with pytest.raises(ValueError, match="optimizer_backend"):
        CollectionConfig(
            output_dir=tmp_path / "invalid", optimizer_backend="unknown",
        )
    with pytest.raises(ValueError, match="workspace_boundary_factor"):
        OptimizerMigrationConfig(workspace_boundary_factor=2.1)

"""Command-line checks for the OpenPI benchmark client."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import benchmark_openpi
from tasktol.benchmark.catalog import resolve_dataset_task
from tasktol.benchmark.openpi_runner import OpenPIBenchmarkConfig


def test_cli_accepts_fixed_button_variant(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_openpi.py", "press_button", "30", "--variant-index", "0"],
    )

    args = benchmark_openpi.parse_args()

    assert args.task == "press_button"
    assert args.count == 30
    assert args.variant_index == 0


def test_cli_rejects_variant_for_task_suite(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_openpi.py", "--all-training-tasks", "--variant-index", "0"],
    )

    with pytest.raises(SystemExit):
        benchmark_openpi.parse_args()


def test_benchmark_config_rejects_negative_variant() -> None:
    with pytest.raises(ValueError, match="scene_variant_index"):
        OpenPIBenchmarkConfig(task="press_button", count=30, scene_variant_index=-1)


def test_cli_and_catalog_accept_tolerance_discrimination_task(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_openpi.py",
            "lying_box_to_plate",
            "10",
            "--tolerance",
            "policy",
        ],
    )
    args = benchmark_openpi.parse_args()
    assert args.task == "lying_box_to_plate"
    assert args.tolerance == "policy"

    task = resolve_dataset_task(
        Path("datasets/does_not_exist"),
        "lying_box_to_plate",
        "panda",
    )
    assert task.directory.name == "lying_box_to_plate"
    assert task.task_id == "Lying rectangular block -> plate"
    assert task.benchmark_only

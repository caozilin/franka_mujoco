import pytest

from analyze_strict_full30_velocity import compare_rows


def row(task_id, seed, success, velocity=None):
    return {"task_id": task_id, "seed": seed, "success": success,
            "reason": "success" if success else "optimizer_failure",
            "rollout": {"standard_metrics": {"velocity_rad_s": velocity}}}


def test_pairs_only_compare_completed_successful_trajectories():
    task_ids = ("example",)
    release = [row("example", 0, True, 1.2), row("example", 1, True, 0.8),
               row("example", 2, True, 1.3), row("example", 3, False),
               row("example", 4, True, None)]
    strict = [row("example", 0, True, 1.0), row("example", 1, True, 1.0),
              row("example", 2, False), row("example", 3, True, 0.9),
              row("example", 4, True, 1.0)]
    result = compare_rows(release, strict, task_ids, range(5))
    totals = result["overall"]
    assert totals["release_success"] == 4
    assert totals["strict_success"] == 4
    assert totals["both_successful_with_valid_velocity"] == 2
    assert totals["release_velocity_worse"] == 1
    assert totals["release_velocity_better"] == 1
    assert totals["release_success_strict_failed"] == 1
    assert totals["strict_success_release_failed"] == 1
    assert totals["invalid_velocity_pairs"] == 1
    assert totals["worse_fraction_among_comparable"] == pytest.approx(0.5)
    assert result["pairs"][0]["relative_change_vs_strict"] == pytest.approx(0.2)
    assert result["pairs"][2]["delta_release_minus_strict_rad_s"] is None


def test_missing_or_duplicate_seed_rejected():
    rows = [row("example", 0, True, 1.0)]
    with pytest.raises(ValueError, match="strict rows"):
        compare_rows(rows, [], ("example",), range(1))
    with pytest.raises(ValueError, match="release rows"):
        compare_rows(rows + rows, rows, ("example",), range(1))

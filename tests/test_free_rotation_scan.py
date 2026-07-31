from __future__ import annotations

import math

import numpy as np

from tasktol.analysis.free_rotation_scan import (
    _TabletopVolume,
    build_scan_paths,
    summarize_rotation_errors,
)


def test_scan_paths_are_reproducible_and_include_extremes() -> None:
    volume = _TabletopVolume(
        center_xy=np.array((0.5, 0.0)),
        half_xy=np.array((0.2, 0.4)),
        table_top_z=0.8,
        z_min=0.87,
        z_max=1.2,
    )
    first = build_scan_paths(volume, 2, 3, 42)
    second = build_scan_paths(volume, 2, 3, 42)
    assert len(first) == 2
    assert [name for name, _ in first[0]] == [name for name, _ in second[0]]
    np.testing.assert_allclose(
        np.stack([point for _, point in first[0]]),
        np.stack([point for _, point in second[0]]),
    )
    names = {name for name, _ in first[0]}
    assert {"near", "far", "left", "right", "low", "high"} <= names
    assert first[0][0][0] == first[0][-1][0] == "anchor"


def test_rotation_summary_uses_absolute_values_without_cancellation() -> None:
    errors = np.radians(np.array((
        (-10.0, 2.0, 3.0),
        (20.0, -4.0, 1.0),
    )))
    summary = summarize_rotation_errors(errors)
    assert summary["axes"]["rx"]["minimum_signed_deg"] == -10.0
    assert summary["axes"]["rx"]["maximum_signed_deg"] == 20.0
    assert summary["axes"]["rx"]["maximum_absolute_deg"] == 20.0
    assert summary["geodesic"]["maximum_deg"] <= math.degrees(math.pi)

"""Reproducibility and bounds for horizontal table randomization."""

from __future__ import annotations

import numpy as np

from teleop.table_randomization import TableRandomizer


def main() -> None:
    center = np.array((0.47, 0.0, 0.25))
    randomizer = TableRandomizer(center)

    disabled = randomizer.sample(-1)
    np.testing.assert_array_equal(disabled.position, center)
    np.testing.assert_array_equal(disabled.xy_offset, np.zeros(2))

    first = randomizer.sample(123456)
    repeated = randomizer.sample(123456)
    different = randomizer.sample(123457)
    np.testing.assert_array_equal(first.position, repeated.position)
    np.testing.assert_array_equal(first.xy_offset, repeated.xy_offset)
    assert not np.array_equal(first.xy_offset, different.xy_offset)
    assert np.all(np.abs(first.xy_offset) <= TableRandomizer.MAX_XY_OFFSET_M)
    assert first.position[2] == center[2]

    samples = np.array([randomizer.sample(seed).xy_offset for seed in range(4096)])
    assert np.all(np.abs(np.mean(samples, axis=0)) < 0.002)
    assert np.all(np.min(samples, axis=0) < -0.058)
    assert np.all(np.max(samples, axis=0) > 0.058)

    try:
        randomizer.sample(-2)
    except ValueError:
        pass
    else:
        raise AssertionError("Seeds below -1 must be rejected")
    print("Deterministic uniform table-randomization checks passed")


if __name__ == "__main__":
    main()

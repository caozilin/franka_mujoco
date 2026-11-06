"""Reproducibility, bounds and reset checks for lighting randomization."""

from __future__ import annotations

import numpy as np

from tasktol.simulation.randomization.light import LightRandomizer
from tasktol.simulation.loader import load_scene_model


def main() -> None:
    model = load_scene_model("Blocks")
    base_position = model.light_pos.copy()
    base_direction = model.light_dir.copy()
    base_ambient = model.light_ambient.copy()
    base_diffuse = model.light_diffuse.copy()
    base_specular = model.light_specular.copy()
    randomizer = LightRandomizer(model)

    disabled = randomizer.sample(-1)
    np.testing.assert_array_equal(disabled.positions, base_position)
    np.testing.assert_array_equal(disabled.directions, base_direction)
    np.testing.assert_array_equal(disabled.ambient, base_ambient)
    np.testing.assert_array_equal(disabled.diffuse, base_diffuse)
    np.testing.assert_array_equal(disabled.specular, base_specular)

    first = randomizer.sample(123456)
    repeated = randomizer.sample(123456)
    different = randomizer.sample(123457)
    for name in ("positions", "directions", "ambient", "diffuse", "specular"):
        np.testing.assert_array_equal(getattr(first, name), getattr(repeated, name))
    assert not np.array_equal(first.diffuse, different.diffuse)
    assert not np.array_equal(first.directions, different.directions)

    limits = randomizer.limits
    assert np.all(first.brightness >= limits.brightness_range[0])
    assert np.all(first.brightness <= limits.brightness_range[1])
    assert np.all(np.abs(first.warmth) <= limits.warmth)
    assert np.all(np.abs(first.direction_angles_deg) <= limits.direction_tilt_deg)
    assert np.all(np.abs(first.position_offsets) <= limits.position_offset_m)
    np.testing.assert_allclose(np.linalg.norm(first.directions, axis=1), 1.0, atol=1e-12)

    randomizer.apply(model, first)
    np.testing.assert_allclose(model.light_diffuse, first.diffuse, atol=3e-8)
    randomizer.apply(model, disabled)
    np.testing.assert_allclose(model.light_pos, base_position, atol=3e-8)
    np.testing.assert_allclose(model.light_dir, base_direction, atol=3e-8)
    np.testing.assert_allclose(model.light_ambient, base_ambient, atol=3e-8)
    np.testing.assert_allclose(model.light_diffuse, base_diffuse, atol=3e-8)
    np.testing.assert_allclose(model.light_specular, base_specular, atol=3e-8)

    try:
        randomizer.sample(-2)
    except ValueError:
        pass
    else:
        raise AssertionError("Seeds below -1 must be rejected")
    print("Deterministic light-randomization checks passed")


if __name__ == "__main__":
    main()

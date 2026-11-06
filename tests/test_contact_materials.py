"""Support/grasp coefficients are independent, without kinematic attachments."""
import mujoco
import numpy as np
import pytest

from tasktol.simulation.contact_materials import (
    PAIR_PREFIX, add_contact_material_pairs, configure_grasp_pair_friction,
    material_for_body,
)


def spec():
    return mujoco.MjSpec.from_string('''<mujoco><worldbody>
      <body name="work_surface"><geom name="table" type="box" size="1 1 .02" friction="1.2 .01 .001"/></body>
      <body name="left_finger" pos="0 0 1"><joint type="slide"/><geom name="finger" type="box" size=".01 .01 .02"/></body>
      <body name="paper_object_box_small_upright" pos="0 0 1">
        <freejoint/><geom name="object" type="box" size=".02 .02 .035" mass=".0672" friction="3 .05 .01" condim="6"/>
      </body>
      <body name="button"><joint type="slide"/><geom name="button_geom" size=".02"/></body>
    </worldbody></mujoco>''')


def test_explicit_pairs_decouple_table_from_grasp_and_preserve_native_model():
    source = spec()
    old = source.compile()
    report = add_contact_material_pairs(source)
    new = source.compile()
    assert len(report["pairs"]) == 2
    assert new.neq == old.neq == 0
    assert new.njnt == old.njnt
    np.testing.assert_array_equal(new.body_mass, old.body_mass)
    np.testing.assert_array_equal(new.geom_size, old.geom_size)
    np.testing.assert_array_equal(new.geom_friction, old.geom_friction)
    np.testing.assert_array_equal(new.geom_contype, old.geom_contype)
    for i in range(new.npair):
        name = new.pair(i).name
        if "support" in name:
            assert new.pair_friction[i, 0] == .35
            assert new.pair_dim[i] == 3
        else:
            assert new.pair_friction[i, 0] == 1.2
    assert all("button_geom" not in [p.geomname1, p.geomname2] for p in source.pairs)


def test_explicit_material_pairs_are_idempotent_and_respect_gripper_option():
    source = spec()
    add_contact_material_pairs(source)
    add_contact_material_pairs(source)
    new = source.compile()
    assert new.npair == 2
    configure_grasp_pair_friction(new, 1.)
    values = new.pair_friction.copy()
    configure_grasp_pair_friction(new, 1.)
    np.testing.assert_array_equal(new.pair_friction, values)
    index = next(i for i in range(new.npair) if "grasp" in new.pair(i).name)
    assert new.pair_friction[index, 0] == .6


@pytest.mark.parametrize("body,profile", (
    ("paper_object_box_large_upright", "box"),
    ("stack_cube_red", "cube"), ("paper_object_cylinder_medium", "cylinder"),
    ("robotwin_bottle_1", "bottle"), ("fruit_pear", "fruit"),
    ("teleop_pot_lid", "lid"), ("board_eraser", "eraser"),
    ("teleop_ball", "sphere"), ("unknown_rigid_object", "rigid"),
))
def test_material_classification(body, profile):
    assert material_for_body(body).name == profile


def test_existing_explicit_pair_is_updated_not_duplicated():
    source = spec()
    source.add_pair(name="round_grasp_old", geomname1="object", geomname2="finger",
                    condim=6, friction=(3, 3, .05, .01, .01))
    add_contact_material_pairs(source)
    model = source.compile()
    assert model.npair == 2
    assert all(model.pair(i).name.startswith(PAIR_PREFIX) for i in range(model.npair))

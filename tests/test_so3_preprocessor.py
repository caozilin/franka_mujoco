"""Analytic scalar solutions, multi-axis witnesses and SO(3) invariance."""
from dataclasses import replace
import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tasktol.tolerance.so3_preprocessor import (
    SO3PreprocessorSettings, _quat_and_jac, preprocess_so3_box, rotation_distance,
)
from benchmark_coordinate_vs_actual_rotation import nominal_pair
from tasktol.geometry import rotation_from_tolerance_coordinates, rotation_tolerance_coordinates
from tasktol.tolerance.frame import box_tolerance_frame


SETTINGS = SO3PreprocessorSettings()


def solve(old, lo, hi, mask, budget=None):
    rotation = Rotation.from_euler('xyz', old, degrees=True).as_matrix()
    return preprocess_so3_box(rotation, np.eye(3), np.eye(3), np.radians(old),
                              np.radians(lo), np.radians(hi), mask,
                              SETTINGS if budget is None else replace(SETTINGS, maximum_step_rad=np.radians(budget)))


def test_harmless_large_prediction_change_is_immediate():
    r = solve((0, 5, 0), (0, -10, 0), (0, 10, 0), (0, 1, 0))
    assert r.latest_compatible and r.global_minimum_proven and r.expansion_rad == 0.
    np.testing.assert_allclose(np.degrees(r.upper), (0, 10, 0))


@pytest.mark.parametrize('axis', range(3))
@pytest.mark.parametrize('sign', (-1, 1))
def test_single_axis_collapse_is_exact_and_expands_only_necessary_side(axis, sign):
    old = np.zeros(3); old[axis] = sign*30
    mask = np.eye(3,dtype=bool)[axis]
    r = solve(old, (0, 0, 0), (0, 0, 0), mask)
    assert r.usable and r.global_minimum_proven and r.incompatibility_proven
    assert r.witness_angle_rad == pytest.approx(SETTINGS.maximum_step_rad, abs=1.e-8)
    assert np.degrees(r.witness[axis]) == pytest.approx(sign*(30-np.degrees(SETTINGS.maximum_step_rad)), abs=1.e-7)
    assert np.count_nonzero(r.upper-r.lower) == 1
    assert r.lower[axis] == 0. if sign > 0 else r.upper[axis] == 0.


def test_zero_dimensions_cannot_unlock_strict_axis():
    r = solve((0, 20, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    assert not r.usable and r.status == 'semantic_set_empty'
    np.testing.assert_array_equal(r.lower, np.zeros(3))
    np.testing.assert_array_equal(r.upper, np.zeros(3))


def test_quaternion_analytic_jacobian_matches_independent_composition():
    e = np.radians((17, -29, 23));q,j=_quat_and_jac(e)
    expected = Rotation.from_euler('xyz', e).as_quat()
    np.testing.assert_allclose(q, np.r_[expected[3],expected[:3]], atol=1.e-15)
    numerical=np.column_stack([(_quat_and_jac(e+np.eye(3)[i]*1.e-6)[0]-_quat_and_jac(e-np.eye(3)[i]*1.e-6)[0])/2.e-6 for i in range(3)])
    np.testing.assert_allclose(j,numerical,atol=1.e-9)


def test_45_degree_case_latest_25_does_not_inherit_euler_delay():
    before,after,_=nominal_pair();frame0=box_tolerance_frame(before);frame1=box_tolerance_frame(after)
    previous=rotation_from_tolerance_coordinates(before,frame0,np.radians((0,30,0)))
    carry=previous@before.T@after
    c=rotation_tolerance_coordinates(carry,after,frame1)
    r=preprocess_so3_box(previous,after,frame1,c,np.radians((0,-25,0)),np.radians((0,25,0)),(0,1,0))
    assert r.latest_compatible and r.expansion_rad == 0.
    assert r.upper[1] == pytest.approx(np.radians(25.))


@pytest.mark.parametrize('mask', list(itertools.product((False,True),repeat=3)))
def test_all_masks_verify_actual_so3_witness_and_preserve_strict_axes(mask):
    old=np.array((25.,-24.,23.))*mask
    r=solve(old,np.zeros(3),np.zeros(3),mask)
    assert r.usable, r.status
    e=r.witness
    np.testing.assert_array_equal(e[~np.array(mask)],0.)
    prior=Rotation.from_euler('xyz',old,degrees=True).as_matrix()
    candidate=Rotation.from_euler('xyz',e).as_matrix()
    assert rotation_distance(candidate,prior)<=SETTINGS.maximum_step_rad+1.e-8
    if sum(mask)>1:
        assert not r.global_minimum_proven


def test_biinvariance_and_zero_pi_distance():
    a=Rotation.from_rotvec((.1,-.2,.3)).as_matrix();b=Rotation.from_rotvec((-.2,.1,.4)).as_matrix()
    f=Rotation.from_rotvec((.5,.7,-.1)).as_matrix()
    assert rotation_distance(f@a,f@b)==pytest.approx(rotation_distance(a,b),abs=1.e-14)
    assert rotation_distance(a@f,b@f)==pytest.approx(rotation_distance(a,b),abs=1.e-14)
    assert rotation_distance(a,a)<1.e-14
    assert rotation_distance(Rotation.from_rotvec((np.pi,0,0)).as_matrix(),np.eye(3))==pytest.approx(np.pi)


def test_semantic_chart_and_bad_predictions_rejected():
    with pytest.raises(ValueError): SO3PreprocessorSettings(semantic_upper=(1.,np.pi/2,1.))
    with pytest.raises(ValueError): solve((0,0,0),(-40,0,0),(40,0,0),(1,0,0))


def test_reference_and_spatial_carry_preserve_nominal_geodesic_step():
    from tasktol.tolerance.release_state import RotationReleaseState
    rng=np.random.default_rng(12)
    for _ in range(20):
        nominal=Rotation.random(random_state=rng).as_matrix()
        physical=Rotation.random(random_state=rng).as_matrix()
        increment=rng.uniform(-np.radians(4.5),np.radians(4.5),3)
        after=Rotation.from_rotvec(increment).as_matrix()@nominal
        state=RotationReleaseState()
        state.begin_stage('pre',optimized_rotation=physical,nominal_rotation=nominal)
        step=state.prepare_cycle(after,np.eye(3),np.ones(3,dtype=bool),-np.ones(3),np.ones(3))
        assert rotation_distance(step.carried_rotation,physical)==pytest.approx(np.linalg.norm(increment),abs=1.e-14)
        assert rotation_distance(after,nominal)<=SETTINGS.maximum_step_rad+1.e-14


def test_known_stage_mask_survives_zero_initial_prediction_and_cannot_change():
    from tasktol.tolerance.release_state import RotationReleaseState
    state=RotationReleaseState(so3_preprocessor=SETTINGS)
    state.begin_stage('pre',optimized_rotation=np.eye(3),nominal_rotation=np.eye(3))
    state.set_stage_tolerant_mask(np.array((False,True,False)))
    step=state.prepare_cycle(np.eye(3),np.eye(3),np.zeros(3,dtype=bool),np.zeros(3),np.zeros(3))
    np.testing.assert_array_equal(step.governor_mask,(False,True,False))
    state.commit(np.eye(3),step)
    up=np.radians((0,30,0))
    step=state.prepare_cycle(np.eye(3),np.eye(3),up>0,-up,up)
    assert step.mask[1]
    with pytest.raises(ValueError):state.set_stage_tolerant_mask(np.array((True,True,True)))


def test_random_incompatibility_certificates_do_not_exclude_a_known_feasible_pose():
    rng=np.random.default_rng(90)
    for _ in range(30):
        known=np.radians(rng.uniform(-25,25,3))
        perturb=Rotation.from_rotvec(rng.normal(size=3)*.015).as_matrix()
        previous=perturb@Rotation.from_euler('xyz',known).as_matrix()
        lo=np.minimum(known,0.);hi=np.maximum(known,0.)
        r=preprocess_so3_box(previous,np.eye(3),np.eye(3),known,lo,hi,(True,True,True))
        assert r.latest_compatible, r.status
        assert r.expansion_rad==0.


def test_near_vertical_heading_jump_reports_empty_instead_of_unlocking():
    before=Rotation.from_euler('x',89.,degrees=True).as_matrix()
    y0=before[:,1];angle=np.radians(1.)
    y1=np.array((np.sin(angle),0.,np.cos(angle)))
    axis=np.cross(y0,y1)
    increment=axis/np.linalg.norm(axis)*np.arctan2(np.linalg.norm(axis),y0@y1)
    after=Rotation.from_rotvec(increment).as_matrix()
    previous=rotation_from_tolerance_coordinates(before,box_tolerance_frame(before),np.radians((0,30,0)))
    frame=box_tolerance_frame(after)
    c=rotation_tolerance_coordinates(previous@before.T@after,after,frame)
    r=preprocess_so3_box(previous,after,frame,c,np.radians((0,-30,0)),np.radians((0,30,0)),(0,1,0))
    assert not r.usable and r.status=='semantic_set_empty'
    assert r.incompatibility_proven
    np.testing.assert_array_equal(r.upper[[0,2]],0.)
    # At exact vertical, retain the project's existing projected-X fallback.
    fallback=box_tolerance_frame(Rotation.from_euler('x',90.,degrees=True).as_matrix())
    np.testing.assert_allclose(fallback.T@fallback,np.eye(3),atol=1.e-14)


def test_pitch_distance_lower_bound_resolves_thin_incompatible_box():
    old=np.radians((-5.5737498799,-20.59350680798,3.79979743875))
    lo=np.radians((-20.8294081156,-12.79497074535,-5.57629489213))
    hi=np.radians((17.1544173828,21.6905941726,16.5729681580))
    previous=Rotation.from_euler('xyz',old).as_matrix()
    r=preprocess_so3_box(previous,np.eye(3),np.eye(3),old,lo,hi,(True,True,True),
                         replace(SETTINGS,certificate_nodes=1))
    assert lo[1]-old[1] > SETTINGS.maximum_step_rad
    assert r.usable and r.incompatibility_proven
    assert r.certificate_nodes == 0
    assert 0. < np.degrees(r.expansion_rad) < .01

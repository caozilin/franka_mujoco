"""Common-coefficient recovery, semantic caps and shared execution regression."""
from dataclasses import replace
import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tasktol.tolerance.so3_preprocessor import (
    SO3PreprocessorSettings, preprocess_so3_box, rotation_distance,
)

SETTINGS = SO3PreprocessorSettings(recovery_strategy='tsr_scalar')


def solve(b, mask, lo=(0.,0.,0.), hi=(0.,0.,0.), settings=SETTINGS):
    b=np.radians(b)
    return preprocess_so3_box(Rotation.from_euler('xyz',b).as_matrix(),np.eye(3),np.eye(3),
                              b,np.radians(lo),np.radians(hi),mask,settings)


def test_inside_axes_are_free_and_latest_compatible_box_unchanged():
    hi=np.array((28.,23.,2.))
    r=solve((-5.,18.,-10.),(1,1,1),-hi,hi)
    assert r.latest_compatible and r.expansion_rad==0.
    np.testing.assert_array_equal(r.upper,np.radians(hi))
    assert abs(r.witness[0]-np.radians(-5.))>np.radians(1.)


@pytest.mark.parametrize('sign',(-1,1))
def test_single_axis_restores_budget_and_correct_signed_face(sign):
    r=solve((0.,sign*30.,0.),(0,1,0))
    assert r.status=='expanded_tsr_scalar' and r.optimization_starts==0
    assert not r.global_minimum_proven
    assert r.witness_angle_rad<=SETTINGS.maximum_step_rad
    assert abs(np.degrees(r.witness[1]))==pytest.approx(30-np.degrees(SETTINGS.maximum_step_rad),abs=2e-6)
    assert r.scalar_coefficient<=r.scalar_safe_coefficient<=r.scalar_semantic_cap
    assert r.scalar_safe_source=='euler_l2_bound'
    assert (r.lower[1]==0.) if sign>0 else (r.upper[1]==0.)


def test_scalar_recovery_never_invokes_slsqp(monkeypatch):
    import tasktol.tolerance.so3_preprocessor as module
    original=module.minimize
    def checked(*args,**kwargs):
        assert kwargs.get('method')!='SLSQP'
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'minimize',checked)
    r=solve((30.,25.,25.),(1,1,1))
    assert r.usable and r.scalar_angle_evaluations>0
    np.testing.assert_allclose(r.witness/np.radians((30.,25.,25.)),r.scalar_coefficient,atol=1e-12)


def test_strict_residual_above_conservative_radius_can_still_fit_true_budget():
    r=solve((6.,25.,0.),(0,1,0))
    assert r.usable and r.tsr_strict_residual_rad>SETTINGS.maximum_step_rad/np.sqrt(3.)
    assert r.scalar_safe_source=='verified_semantic_endpoint'
    assert r.witness[0]==r.lower[0]==r.upper[0]==0.


def test_semantic_cap_prevents_expansion_to_outside_b():
    r=solve((35.,0.,0.),(1,0,0))
    assert r.usable and r.scalar_semantic_cap==pytest.approx(30/35)
    assert np.degrees(r.upper[0])<=30.+1e-9
    assert r.witness_angle_rad<=SETTINGS.maximum_step_rad


def test_no_feasible_semantic_pose_preserves_strict_zero():
    r=solve((20.,25.,0.),(0,1,0))
    assert not r.usable and r.status=='semantic_set_empty'
    assert r.lower[0]==r.upper[0]==0.


def test_fixed_path_can_fail_despite_a_joint_semantic_solution():
    # Z is already inside its box, so the scalar path freezes it. With that
    # yaw fixed, changing pitch alone cannot remove the 7.916-degree roll.
    b=(7.916199112926247,26.130568229413953,-4.465963194601185)
    lo=(0.,-16.98609512893024,-10.757830867984378)
    hi=(0.,16.432824477872323,7.970126988507887)
    scalar=solve(b,(0,1,1),lo,hi)
    joint=solve(b,(0,1,1),lo,hi,replace(SETTINGS,recovery_strategy='joint'))
    assert scalar.status=='scalar_path_unresolved' and not scalar.usable
    assert joint.usable and joint.witness_angle_rad<=SETTINGS.maximum_step_rad+1e-8
    assert abs(joint.witness[2]-np.radians(b[2]))>np.radians(1.)
    assert scalar.lower[0]==scalar.upper[0]==0.


def test_conservative_radius_equality_does_not_reject_by_itself():
    # Equality means the analytic construction must fully remove the free-axis
    # residual. The less conservative real-angle check may then reduce it.
    r=solve((4.5,25.,0.),(0,1,0))
    assert r.usable and r.tsr_strict_residual_rad==pytest.approx(np.radians(4.5))
    assert r.witness_angle_rad<=SETTINGS.maximum_step_rad


def test_unknown_latest_compatibility_is_not_relabelled_as_incompatible(monkeypatch):
    import tasktol.tolerance.so3_preprocessor as module
    class Failed:
        x=np.zeros(3)
    monkeypatch.setattr(module,'minimize',lambda *a,**k:Failed())
    # The existing known-compatible example needs a search to move its inside X.
    r=solve((-5.,18.,-10.),(1,1,1),(-28.,-23.,-2.),(28.,23.,2.),
            replace(SETTINGS,certificate_nodes=1))
    assert not r.usable and r.status=='latest_compatibility_unresolved'
    assert r.latest_compatible is None and not r.incompatibility_proven


def test_random_masks_frames_and_asymmetric_boxes_independent_witness_validation():
    rng=np.random.default_rng(20261025)
    for mask in itertools.product((False,True),repeat=3):
        mask=np.array(mask)
        for _ in range(20):
            b=np.radians(rng.uniform(-35.,35.,3))*mask
            frame=Rotation.random(random_state=rng).as_matrix()
            ref=Rotation.random(random_state=rng).as_matrix()
            previous=frame@Rotation.from_euler('xyz',b).as_matrix()@frame.T@ref
            lo=-np.radians(rng.uniform(0.,15.,3))*mask
            hi=np.radians(rng.uniform(0.,15.,3))*mask
            r=preprocess_so3_box(previous,ref,frame,b,lo,hi,mask,SETTINGS)
            if not r.usable:continue
            candidate=frame@Rotation.from_euler('xyz',r.witness).as_matrix()@frame.T@ref
            assert rotation_distance(candidate,previous)<=SETTINGS.maximum_step_rad+1e-8
            assert np.all(r.lower>=-np.pi/6-1e-10) and np.all(r.upper<=np.pi/6+1e-10)
            np.testing.assert_array_equal(r.witness[~mask],0.)
            if r.scalar_coefficient is not None:
                p=np.clip(b,lo,hi);delta=np.where(mask,b-p,0.)
                np.testing.assert_allclose(r.witness,p+r.scalar_coefficient*delta,atol=1e-12)


@pytest.mark.parametrize('values',({'recovery_strategy':'bad'},{'scalar_scan_steps':0},
                                  {'scalar_bisection_steps':0},{'scalar_scan_steps':1.5}))
def test_bad_scalar_settings(values):
    with pytest.raises(ValueError):SO3PreprocessorSettings(**values)


def test_tsr_scalar_closed_loop_uses_shared_backend_and_fk_audit(tmp_path):
    from benchmark_so3_tolerance_preprocessor import run_case,audit_closed_loop
    summary=run_case(('empty','zero_z','stress','so3_tsr_reject',0),tmp_path)
    assert summary['finished'] and summary['published_over_budget']==0
    audit,=audit_closed_loop(tmp_path)
    assert audit['independent_accepted_frames']==24
    assert audit['independent_published_over_budget']==0
    assert audit['recovery_events'][0]['frames']==4

"""Squared face-expansion objective and coupled SO(3) recovery regressions."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tasktol.tolerance.so3_preprocessor import (
    SO3PreprocessorSettings, _box_expansion_objective, preprocess_so3_box, rotation_distance,
)


def test_squared_distance_equals_eliminated_boundary_slacks_and_has_exact_gradient():
    lower=np.radians((-20.,-5.,-15.));upper=np.radians((10.,18.,25.))
    e=np.radians((-25.,12.,28.))
    value,gradient=_box_expansion_objective(e,lower,upper)
    lower_slack=np.maximum(lower-e,0.);upper_slack=np.maximum(e-upper,0.)
    assert value==pytest.approx(.5*(lower_slack@lower_slack+upper_slack@upper_slack))
    np.testing.assert_allclose(gradient,upper_slack-lower_slack,atol=1.e-15)
    h=1.e-7
    numerical=np.array([(_box_expansion_objective(e+axis*h,lower,upper)[0]-
                         _box_expansion_objective(e-axis*h,lower,upper)[0])/(2*h) for axis in np.eye(3)])
    np.testing.assert_allclose(gradient,numerical,atol=1.e-10)


@pytest.mark.parametrize('face',(-.2,.3))
def test_squared_gradient_is_continuous_at_box_faces(face):
    lower=np.full(3,-.2);upper=np.full(3,.3)
    gradients=[_box_expansion_objective(np.array((face+d,0.,0.)),lower,upper)[1] for d in (-1.e-9,0.,1.e-9)]
    np.testing.assert_allclose(gradients,0.,atol=1.1e-9)


def test_latest_box_uses_free_inside_axes_without_changing_their_boundaries():
    c=np.radians((-5.,18.,-10.));upper=np.radians((28.,23.,2.))
    previous=Rotation.from_euler('xyz',c).as_matrix()
    result=preprocess_so3_box(previous,np.eye(3),np.eye(3),c,-upper,upper,(True,True,True))
    assert result.latest_compatible and result.objective_value<1.e-20
    assert result.global_minimum_proven
    np.testing.assert_array_equal(result.lower,-upper)
    np.testing.assert_array_equal(result.upper,upper)
    assert result.witness_angle_rad<=SO3PreprocessorSettings().maximum_step_rad+1.e-8
    assert abs(result.witness[0]-c[0])>np.radians(1.)


def test_multi_axis_squared_recovery_beats_a_verified_feasible_old_l1_candidate():
    old=np.radians((30.,25.,25.));previous=Rotation.from_euler('xyz',old).as_matrix();zero=np.zeros(3)
    settings=SO3PreprocessorSettings()
    squared=preprocess_so3_box(previous,np.eye(3),np.eye(3),old,zero,zero,(True,True,True),settings)
    l1=preprocess_so3_box(previous,np.eye(3),np.eye(3),old,zero,zero,(True,True,True),
                         replace(settings,expansion_objective='l1',max_starts=1))
    assert squared.usable and l1.usable
    assert squared.expansion_objective=='squared_l2'
    assert squared.objective_value==pytest.approx(.5*squared.expansion_squared_rad2)
    assert squared.expansion_squared_rad2<l1.expansion_squared_rad2-1.e-5
    assert not squared.global_minimum_proven
    assert 2<=squared.optimization_starts<=3
    candidate=Rotation.from_euler('xyz',squared.witness).as_matrix()
    assert rotation_distance(candidate,previous)<=settings.maximum_step_rad+1.e-8


@pytest.mark.parametrize('settings',[{'expansion_objective':'l2_norm'},{'max_starts':0},{'max_starts':4}])
def test_invalid_objective_configuration_rejected(settings):
    with pytest.raises(ValueError):SO3PreprocessorSettings(**settings)

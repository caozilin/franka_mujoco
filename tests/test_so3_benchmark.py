"""Public configuration and the maintained physical execution chain."""
import numpy as np
import pytest

from benchmark_so3_tolerance_preprocessor import audit_closed_loop, proportional_comparison, run_case
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig
from tasktol.tolerance.so3_preprocessor import SO3PreprocessorSettings


@pytest.mark.parametrize('extra,match', [
    ({'preset_horizon':2},'single-step'),
    ({'maximum_release_coordinate_step_rad':np.radians(4.5)},'only one'),
])
def test_public_configuration_rejects_incompatible_modes(tmp_path,extra,match):
    with pytest.raises(ValueError,match=match):
        BenchmarkEnvironmentConfig(output_dir=tmp_path,so3_preprocessor=SO3PreprocessorSettings(),**extra)


def test_so3_zero_collapse_uses_official_backend_and_independent_fk(tmp_path):
    result=run_case(('empty','zero_z','stress','so3_reject',0),tmp_path)
    assert result['finished']
    assert result['stable_frames']==24
    assert result['rejected_frames']==0
    assert result['published_over_budget']==0
    assert result['mask_changes']==0
    audit,=audit_closed_loop(tmp_path)
    assert audit['independent_accepted_frames']==24
    assert audit['independent_published_over_budget']==0
    assert audit['independent_fk_max_error_rad']<1.e-10
    assert audit['preprocessing_replay_max_boundary_error_rad']<1.e-8
    assert audit['recovery_events'][0]['frames']==4


def test_common_coefficient_is_safe_under_its_assumptions_but_can_delay_latest_box(tmp_path):
    result=proportional_comparison(tmp_path,samples=512)
    assert result['budget_violations']==0
    assert result['unnecessary_delays']>0
    example=result['counterexample']
    assert example['clamped_angle_deg']==pytest.approx(8.)
    assert example['compatible_angle_deg']<np.degrees(SO3PreprocessorSettings().maximum_step_rad)
    assert example['fixed_ray_extra_z_deg']>0.

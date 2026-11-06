from copy import deepcopy
import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('botorch')
from literature_botorch_search import LiteratureJointSearch
from tests.test_botorch_joint_search import history


@pytest.mark.parametrize('profile', ['dsp', 'dsp_warp'])
def test_official_profile_bounds_data_roles_and_reproducible_resume(profile):
    torch.set_num_threads(1)
    options = dict(profile=profile, fit_maxiter=10, sobol_points=16, restarts=1, optimizer_maxiter=10)
    a = LiteratureJointSearch([30.]+[0.]*11, 123, history(), **options)
    caps = a.ask()
    assert 0 <= caps[0] <= 30 and not any(caps[1:])
    assert a.pending_diagnostic['objective_indices'] == [0, 1, 3]
    gp = a.models['objective']
    prior = gp.covar_module.base_kernel.lengthscale_prior
    assert prior.loc.item() == pytest.approx(math.sqrt(2))
    assert hasattr(gp, 'input_transform') == (profile == 'dsp_warp')
    assert not hasattr(a.models['solver'], 'input_transform')
    state = deepcopy(a.state)
    b = LiteratureJointSearch([30.]+[0.]*11, 123, history(), state=state, **options)
    assert b.ask() == caps
    assert np.isfinite([a.pending_diagnostic['log_cei']]).all()
    other = 'dsp' if profile == 'dsp_warp' else 'dsp_warp'
    with pytest.raises(ValueError, match='configuration'):
        LiteratureJointSearch([30.]+[0.]*11, 123, history(), state=state,
            **dict(options, profile=other))

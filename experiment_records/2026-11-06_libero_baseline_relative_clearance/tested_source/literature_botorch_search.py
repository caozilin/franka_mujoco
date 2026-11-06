"""Published input-model variants; unchanged three-model full-domain CEI.

Dimension-scaled prior: Hvarfner et al., ICML2024, official BoTorch helper.
Input warp: Snoek et al., ICML2014; official BoTorch's differentiable
Kumaraswamy approximation, with its documented LogNormal(0,sqrt(.75)) prior.
The independent Bernoulli variational classifier stays unwarped: its MLL is
fitted on the underlying GP, not the wrapper input transform. Both exact
regressors learn their own warps through the official ExactGP training path.
"""
from __future__ import annotations

from math import sqrt

import torch
from botorch.models.transforms.input import Warp
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
from gpytorch.kernels import ScaleKernel
from gpytorch.priors import GammaPrior, LogNormalPrior

from botorch_joint_search import BoTorchJointSearch


class LiteratureJointSearch(BoTorchJointSearch):
    def __init__(self, *args, profile='dsp', **kwargs):
        if profile not in ('dsp', 'dsp_warp'):
            raise ValueError('Unknown literature model profile')
        self.profile = profile
        self.fit_description = ('cold deterministic per-query; no MCMC; '
            'official DSP prior; ' + ('regression-only Kumaraswamy warp' if profile == 'dsp_warp' else 'no warp'))
        self.kernel_description = ('ARD Matern5/2 + scale; official dimension-scaled LogNormal lengths '
            '(Hvarfner ICML2024); Gamma(2,.15) variance; ' +
            ('independent Kumaraswamy V/c warps, LogNormal(0,sqrt(.75)); solver unwarped'
             if profile == 'dsp_warp' else 'no input warp'))
        super().__init__(*args, **kwargs)

    def make_kernel(self, dimensions):
        return ScaleKernel(get_covar_module_with_dim_scaled_prior(
            ard_num_dims=dimensions, use_rbf_kernel=False),
            outputscale_prior=GammaPrior(2., .15))

    def make_input_transform(self, dimensions, name):
        if self.profile != 'dsp_warp' or name == 'solver':
            return None
        return Warp(d=dimensions, indices=list(range(dimensions)),
            concentration1_prior=LogNormalPrior(0., sqrt(.75)),
            concentration0_prior=LogNormalPrior(0., sqrt(.75)),
            bounds=torch.stack((torch.zeros(dimensions, dtype=torch.double),
                torch.ones(dimensions, dtype=torch.double))))

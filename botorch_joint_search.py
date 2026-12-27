"""Full-domain three-model CEI using BoTorch / GPyTorch, without rollout code.

This is a new MAP/variational-inference method, not an equivalent implementation
of Spearmint's hyperparameter-marginalized T1. EI and both constraint factors
are multiplied under independent surrogate models (evaluated in log space).
"""
from __future__ import annotations

from copy import deepcopy
import time
import warnings

import numpy as np
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from botorch.optim import optimize_acqf
from botorch.optim.fit import fit_gpytorch_mll_scipy
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood, VariationalELBO
from gpytorch.priors import GammaPrior
from torch.quasirandom import SobolEngine

from benchmark_paper_cbo import stable_seed


def kernel(dimensions):
    return ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=dimensions,
        lengthscale_prior=GammaPrior(3., 6.)), outputscale_prior=GammaPrior(2., .15))


class ThreeModelLogCEI(AcquisitionFunction):
    """q=1 log(EI_min(V) P(R=1) P(c>=5mm|R=1)).

    BernoulliLikelihood uses a probit link: integrating its latent Gaussian is
    Phi(mu/sqrt(1+var)), not Phi(mu/sqrt(var)). With no qualified incumbent,
    acquisition is feasibility only; missing regressors contribute probability
    1/2 rather than invented objective/distance observations.
    """
    def __init__(self, objective, solver, clearance, best_f, clearance_threshold):
        super().__init__(model=objective)
        self.solver = solver
        self.clearance = clearance
        self.threshold = None if clearance_threshold is None else float(clearance_threshold)
        self.ei = (LogExpectedImprovement(objective, best_f=best_f, maximize=False)
            if objective is not None and best_f is not None else None)

    def forward(self, X):
        if X.shape[-2] != 1:
            raise ValueError('Only sequential q=1 acquisition is supported')
        latent = self.solver.posterior(X)
        mu, var = latent.mean.squeeze(-1).squeeze(-1), latent.variance.squeeze(-1).squeeze(-1)
        result = torch.special.log_ndtr(mu / torch.sqrt(1. + var))
        if self.clearance is not None:
            p = self.clearance.posterior(X)
            z = (p.mean.squeeze(-1).squeeze(-1)-self.threshold) / p.variance.squeeze(-1).squeeze(-1).clamp_min(1e-18).sqrt()
            result = result + torch.special.log_ndtr(z)
        elif self.threshold is not None:
            result = result - np.log(2.)
        if self.ei is not None:
            result = result + self.ei(X)
        return result


class BoTorchJointSearch:
    """Continuous signed PRE6+POST6 within declared 0..30 maxima, exact resume.

    Fits start from the same priors on every ask. Query-specific seeds are
    isolated from ambient RNG, so checkpoints need no opaque fitted GP objects.
    Small datasets use all solver observations as fixed inducing locations.
    """
    kernel_description = 'ARD Matern5/2 + scale; Gamma(3,6) lengths; Gamma(2,.15) variance'
    fit_description = 'cold deterministic per-query; no input warping or MCMC'
    objective_fields = ('observed_velocity_rad_s', 'velocity_rad_s')

    def make_kernel(self, dimensions):
        return kernel(dimensions)

    def make_input_transform(self, dimensions, name):
        return None

    def __init__(self, maximum, seed, history, *, state=None, fit_maxiter=100,
                 sobol_points=1024, restarts=8, optimizer_maxiter=100,
                 clearance_m=.005, clearance_strict=False, constraint_metric='minimum_clearance_m'):
        if not np.isfinite(clearance_m) or clearance_m < 0:
            raise ValueError('Clearance threshold must be finite and nonnegative')
        if constraint_metric not in ('minimum_clearance_m', 'clearance_margin_m', None):
            raise ValueError('Unknown clearance constraint metric')
        self.constraint_metric = constraint_metric
        self.clearance_m = float(clearance_m)
        self.clearance_strict = bool(clearance_strict)
        self.maximum = np.asarray(maximum, float)
        if (self.maximum.shape != (12,) or not np.isfinite(self.maximum).all()
                or np.any(self.maximum < 0) or np.any(self.maximum > 30) or not np.any(self.maximum)):
            raise ValueError('Require nonempty finite declared 12D maxima within 0..30 degrees')
        if (fit_maxiter < 1 or optimizer_maxiter < 1 or sobol_points < 2
                or sobol_points & (sobol_points-1) or not 1 <= restarts <= sobol_points):
            raise ValueError('Invalid fit/acquisition budget')
        self.active = np.flatnonzero(self.maximum)
        self.seed = int(seed)
        self.configuration = dict(version=1, maximum=self.maximum.tolist(), seed=self.seed,
            fit_maxiter=int(fit_maxiter), sobol_points=int(sobol_points), restarts=int(restarts),
            optimizer_maxiter=int(optimizer_maxiter), duplicate_unit_tolerance=1e-8,
            clearance_m=self.clearance_m, dtype='float64', device='cpu',
            kernel=self.kernel_description,
            regressors='exact GP MAP; fixed standardized observation variance 1e-6',
            solver='Bernoulli probit variational GP; all fixed inducing locations; ELBO MAP',
            acquisition='independent-model q=1 logCEI; full domain; Sobol + L-BFGS-B',
            fit_start=self.fit_description,
            botorch_version=__import__('botorch').__version__,
            gpytorch_version=__import__('gpytorch').__version__, torch_version=torch.__version__)
        if self.constraint_metric != 'minimum_clearance_m':
            self.configuration['constraint_metric'] = self.constraint_metric
        if self.clearance_strict:
            self.configuration['clearance_comparison'] = '>'
        _, qualified_objective = self.objective_fields
        # The benchmark can replace the module-level factory. Compare travel
        # overrides to the defining class's velocity fields in every context.
        if self.objective_fields != __class__.objective_fields:
            self.configuration['objective_fields'] = list(self.objective_fields)
        initial = [dict(deepcopy(r), index=i, query_index=i) for i, r in enumerate(history)]
        if not initial:
            raise ValueError('Need at least one initial observation')
        self._validate_rows(initial)
        qualified = [r[qualified_objective] for r in initial if r['success']]
        distances = [r[self.constraint_metric]*1000 for r in initial if r['trajectory_complete']
                     and self.constraint_metric is not None]
        vstd = float(np.std(qualified)) if qualified else 0.
        anchor = dict(velocity_offset=float(np.mean(qualified)) if qualified else 0.,
            velocity_scale=vstd if vstd > 1e-12 else 1.,
            clearance_offset_mm=float(np.mean(distances)) if distances else 1000*self.clearance_m,
            clearance_scale_mm=max(float(np.std(distances)) if distances else 0., 1.))
        self.state = deepcopy(state) if state is not None else dict(
            configuration=deepcopy(self.configuration), observations=initial,
            initial_queries=len(initial), normalization=anchor, diagnostics=[])
        if (self.state['configuration'] != self.configuration
                or self.state['initial_queries'] != len(initial)
                or self.state['observations'][:len(initial)] != initial
                or self.state['normalization'] != anchor):
            raise ValueError('Changed BoTorch configuration or initial history')
        self._validate_rows(self.state['observations'])
        extra = len(self.state['observations'])-len(initial)
        if (len(self.state['diagnostics']) != extra or any(
                r['index'] != i or r['query_index'] != i for i, r in enumerate(self.state['observations']))):
            raise ValueError('Nonchronological checkpoint')
        self.pending = None
        self.last_timing = {}

    @staticmethod
    def coordinates(row):
        return row['actual_pre_caps_deg'] + row['actual_post_caps_deg']

    def _validate_rows(self, rows):
        points = []
        observed_objective, qualified_objective = self.objective_fields
        for r in rows:
            x = np.asarray(self.coordinates(r), float)
            if x.shape != (12,) or not np.isfinite(x).all() or np.any(x < 0) or np.any(x > self.maximum):
                raise ValueError('Invalid physical coordinates')
            points.append(x)
            complete = r['trajectory_complete']
            if r['solver_pass'] is not complete:
                raise ValueError('Solver label must mean complete admissible kinematics')
            if complete:
                v = r[observed_objective]
                c = r.get(self.constraint_metric) if self.constraint_metric is not None else 0.
                if self.constraint_metric == 'clearance_margin_m' and (r.get('minimum_clearance_m') is None
                        or not np.isfinite(r['minimum_clearance_m'])):
                    raise ValueError('Relative feedback must retain finite absolute clearance')
                qualifies = self.constraint_metric is None or (c is not None and (
                    c > self.clearance_m if self.clearance_strict else c >= self.clearance_m))
                if (v is None or c is None or not np.isfinite([v, c]).all() or v < 0
                        or r['other_pass'] is not True or r['success'] != qualifies
                        or r[qualified_objective] != (v if qualifies else None)):
                    raise ValueError('Invalid complete objective/clearance feedback')
            elif (r['success'] or any(r.get(k) is not None for k in (
                    observed_objective, 'minimum_clearance_m', 'clearance_margin_m', qualified_objective))):
                raise ValueError('Do not fabricate incomplete objective/clearance')
        if len(set(map(tuple, points))) != len(points):
            raise ValueError('Duplicate physical observations')

    def _unit(self, rows):
        return torch.tensor(np.asarray([self.coordinates(r) for r in rows])[:, self.active]/self.maximum[self.active], dtype=torch.double)

    def _fit(self):
        rows = self.state['observations']
        observed_objective, qualified_objective = self.objective_fields
        complete = [r for r in rows if r['trajectory_complete']]
        anchor = self.state['normalization']
        self.fit_diagnostics = {}
        def fit(mll, name):
            def optimizer(*args, **kwargs):
                result = fit_gpytorch_mll_scipy(*args, **kwargs)
                self.fit_diagnostics[name] = dict(status=result.status.name,
                    iterations=int(result.step), negative_mll=float(result.fval),
                    message=result.message)
                return result
            # Use the framework's optimizer and retry/error policy; record its
            # result even if it handles an iteration-limit warning internally.
            return fit_gpytorch_mll(mll, optimizer=optimizer, max_attempts=1,
                optimizer_kwargs=dict(options=dict(maxiter=self.configuration['fit_maxiter'], ftol=1e-9)))
        def regression(values, name):
            if not complete:
                return None
            y = torch.tensor(values, dtype=torch.double).unsqueeze(-1)
            gp = SingleTaskGP(self._unit(complete), y, train_Yvar=torch.full_like(y, 1e-6),
                covar_module=self.make_kernel(len(self.active)), mean_module=ConstantMean(), outcome_transform=None,
                input_transform=self.make_input_transform(len(self.active), name)).double()
            fit(ExactMarginalLogLikelihood(gp.likelihood, gp), name)
            gp.eval()
            return gp
        objective = regression([(r[observed_objective]-anchor['velocity_offset'])/anchor['velocity_scale'] for r in complete], 'objective')
        clearance = (regression([(r[self.constraint_metric]*1000-anchor['clearance_offset_mm'])/anchor['clearance_scale_mm']
                                 for r in complete], 'clearance') if self.constraint_metric is not None else None)
        x = self._unit(rows)
        y = torch.tensor([float(r['solver_pass']) for r in rows], dtype=torch.double).unsqueeze(-1)
        solver = SingleTaskVariationalGP(x, y, likelihood=BernoulliLikelihood(),
            covar_module=self.make_kernel(len(self.active)), mean_module=ConstantMean(),
            inducing_points=x.clone(), learn_inducing_points=False).double()
        fit(VariationalELBO(solver.likelihood, solver.model, num_data=len(rows)), 'solver')
        solver.eval()
        feasible = [r[qualified_objective] for r in rows if r['success']]
        target = (min(feasible)-anchor['velocity_offset'])/anchor['velocity_scale'] if feasible else None
        threshold = ((1000*self.clearance_m-anchor['clearance_offset_mm'])/anchor['clearance_scale_mm']
                     if self.constraint_metric is not None else None)
        self.models = dict(objective=objective, solver=solver, clearance=clearance)
        return ThreeModelLogCEI(objective, solver, clearance, target, threshold)

    def _distinct(self, points):
        seen = self._unit(self.state['observations'])
        distance = (points[:, None, :]-seen[None, :, :]).abs().amax(-1).amin(-1)
        return distance > self.configuration['duplicate_unit_tolerance']

    def ask(self):
        if self.pending is not None:
            raise RuntimeError('Tell required before ask')
        n = len(self.state['observations'])
        # Isolate torch RNG; SciPy selection below has explicit initial points.
        with torch.random.fork_rng(devices=[]), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            torch.manual_seed(stable_seed(self.seed, 'botorch_fit', n))
            start = time.monotonic()
            acquisition = self._fit()
            fit_seconds = time.monotonic()-start
            start = time.monotonic()
            engine = SobolEngine(len(self.active), scramble=True, seed=stable_seed(self.seed, 'botorch_screen', n))
            screen = engine.draw(self.configuration['sobol_points'], dtype=torch.double)
            screen = screen[self._distinct(screen)]
            with torch.no_grad():
                values = acquisition(screen.unsqueeze(-2))
            if not torch.isfinite(values).all() or len(screen) < self.configuration['restarts']:
                raise FloatingPointError('Invalid acquisition screening')
            order = torch.argsort(values, descending=True, stable=True)
            starts = screen[order[:self.configuration['restarts']]].unsqueeze(-2)
            candidates, _ = optimize_acqf(acquisition, bounds=torch.stack((torch.zeros(len(self.active), dtype=torch.double),
                torch.ones(len(self.active), dtype=torch.double))), q=1,
                num_restarts=self.configuration['restarts'], raw_samples=None,
                batch_initial_conditions=starts, return_best_only=False, retry_on_optimization_warning=False,
                options=dict(maxiter=self.configuration['optimizer_maxiter'], batch_limit=self.configuration['restarts'],
                    ftol=1e-9, gtol=1e-6))
            pool = torch.cat((screen, candidates.detach().reshape(-1, len(self.active)).clamp(0, 1)))
            pool = pool[self._distinct(pool)]
            with torch.no_grad():
                scores = acquisition(pool.unsqueeze(-2))
            if not torch.isfinite(scores).all():
                raise FloatingPointError('Nonfinite acquisition after optimization')
            chosen = int(scores.argmax())
            caps = np.zeros(12)
            caps[self.active] = pool[chosen].numpy()*self.maximum[self.active]
            self.pending = caps.tolist()
            self.last_timing = dict(fit_seconds=fit_seconds, acquisition_seconds=time.monotonic()-start)
            complete = [r['index'] for r in self.state['observations'] if r['trajectory_complete']]
            self.pending_diagnostic = dict(after_queries=n, objective_indices=complete,
                solver_indices=list(range(n)), clearance_indices=complete if self.constraint_metric is not None else [],
                log_cei=float(scores[chosen]), screen_best_log_cei=float(values.max()),
                warnings=[f'{type(w.message).__name__}: {w.message}' for w in caught],
                gp_fits=deepcopy(self.fit_diagnostics),
                domain='full unit box', optimized_candidate_count=len(candidates))
        return list(self.pending)

    def tell(self, caps, row):
        if self.pending is None or self.pending != list(caps) or list(caps) != self.coordinates(row):
            raise ValueError('Wrong pending feedback coordinates')
        self._validate_rows([row])
        n = len(self.state['observations'])
        self.state['observations'].append(dict(deepcopy(row), index=n, query_index=n,
            pre_caps_deg=list(caps), search_caps_deg=list(caps), observation_source='additional_joint_botorch_query'))
        self.state['diagnostics'].append(deepcopy(self.pending_diagnostic))
        self.pending = None

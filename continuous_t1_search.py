"""Continuous T1: unchanged author GP inference, Sobol + bounded L-BFGS-B.

Only the acquisition maximizer and coordinate registration differ from the
finite-grid T1. This module has no robot execution or trajectory evaluator.
"""
from __future__ import annotations

from types import SimpleNamespace
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.stats import norm, qmc

from benchmark_paper_cbo import load_author, stable_seed
from benchmark_three_model_uncensored import FullTableThreeModelSearch

CONTINUOUS_CACHE = Path('analysis_results/spearmint_reference_continuous')


def load_gradient_author(cache):
    author = load_author(cache)
    from spearmint.transformations.transformer import Transformer
    expected = (cache/'python3/spearmint/transformations/transformer.py').resolve()
    if Path(Transformer.backward_pass.__code__.co_filename).resolve()!=expected:
        # Tests may have imported the original value-only cache first. Bind only
        # the equivalent Python 3 backward pass from the recorded new cache;
        # no prediction, kernel, prior or MCMC implementation is replaced.
        name = 'spearmint.transformations._continuous_gradient_compat'
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name,expected)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        Transformer.backward_pass = module.Transformer.backward_pass
    return author


class ContinuousT1Search(FullTableThreeModelSearch):
    objective_name = 'velocity_rad_s'
    coordinate_count = 6

    def objective_observation(self,row):
        return row['observed_velocity_rad_s']

    def qualified_objective(self,row):
        return row['velocity_rad_s']

    def __init__(self, maximum_caps, seed, *, initial_caps, sobol_points=1024,
                 restarts=8, optimizer_maxiter=100, duplicate_tolerance=1e-8, **kwargs):
        maximum = np.asarray(maximum_caps, dtype=float)
        dimensions = self.coordinate_count
        if maximum.shape != (dimensions,) or not np.all(np.isfinite(maximum)) or np.any((maximum<0)|(maximum>30)):
            raise ValueError(f'Require {dimensions} finite 0..30 degree bounds')
        if (sobol_points<2 or sobol_points & (sobol_points-1) or
                not 1<=restarts<=sobol_points or optimizer_maxiter<1 or duplicate_tolerance<=0):
            raise ValueError('Invalid continuous acquisition settings')
        initial = np.asarray(initial_caps, dtype=float)
        if (initial.ndim!=2 or initial.shape[1]!=dimensions or not np.all(np.isfinite(initial))
                or np.any(initial<0) or np.any(initial>maximum)
                or not np.array_equal(initial.min(axis=0), np.zeros(dimensions))
                or not np.array_equal(initial.max(axis=0),maximum)
                or not np.any(np.all(initial==0,axis=1))
                or not np.any(np.all(initial==maximum,axis=1))):
            raise ValueError('Initial points must cover both fixed box endpoints')
        kwargs.setdefault('cache',CONTINUOUS_CACHE)
        super().__init__(sorted(initial.tolist()), seed, initial_caps=initial.tolist(), retain=True,
                         objective_normalization='initial_feasible', reburn=False, **kwargs)
        self.maximum, self.active, self.seed = maximum, maximum>0, seed
        self.configuration = dict(maximum_caps=maximum.tolist(), sobol_points=sobol_points,
            restarts=restarts, optimizer_maxiter=optimizer_maxiter, duplicate_tolerance=duplicate_tolerance,
            optimizer_factr=1e7, optimizer_pgtol=1e-8, optimizer_maxls=20,
            selection='seeded Sobol screening + multistart L-BFGS-B; retain best screened point')
        old = self.state.get('continuous_configuration')
        if old is not None and old!=self.configuration:
            raise ValueError('Changed continuous configuration')
        if old is None and self.state['observations']:
            raise ValueError('Cannot migrate discrete observations into continuous checkpoint')
        self.state['continuous_configuration'] = self.configuration
        stored = self.state.setdefault('continuous_points',self.caps.tolist())
        if stored[:len(initial)]!=self.caps.tolist():
            raise ValueError('Changed continuous initial coordinate registration')
        self.caps = np.asarray(stored,dtype=float)
        if (self.caps.shape[1]!=dimensions or not np.all(np.isfinite(self.caps))
                or np.any(self.caps<0) or np.any(self.caps>maximum)):
            raise ValueError('Invalid saved continuous coordinates')
        self.x = self.caps[:,self.active]/maximum[self.active]
        for row in self.state['observations']:
            if row['pre_caps_deg']!=self.caps[row['index']].tolist():
                raise ValueError('Changed continuous observation coordinate')
        if len(self.caps)!=max(len(initial),len(self.state['observations'])):
            raise ValueError('Uncommitted continuous coordinate in saved checkpoint')
        self.last_timing = dict(fit_seconds=0., acquisition_seconds=0.)

    def fit_acquisition(self):
        """Fit exactly once, then expose deterministic value/gradient closures."""
        GP, GPClassifier, average, compute_ei = load_gradient_author(self.cache)
        obs = self.state['observations']
        solver_rows = [o for o in obs if o['solver_pass'] is not None]
        distance_rows = [o for o in obs if o['trajectory_complete']]
        selected = self.selected_objective_rows(obs)
        feasible = [o for o in obs if o['success']]
        constraints = []
        solver = None
        if solver_rows:
            solver = GPClassifier(self.x.shape[1],likelihood='step',**self.options)
            self.fit_model('constraint',solver,[o['index'] for o in solver_rows],
                           np.array([float(o['solver_pass']) for o in solver_rows]))
            constraints.append(solver)
        self._freeze_clearance_normalization()
        anchor = self.state['clearance_normalization']
        threshold = (self.clearance_m*1000-anchor['offset_mm'])/anchor['scale_mm']
        distance = None
        if distance_rows:
            distance = GP(self.x.shape[1],likelihood='noiseless',**self.options)
            values = np.array([o['minimum_clearance_m']*1000 for o in distance_rows])
            self.fit_model('clearance',distance,[o['index'] for o in distance_rows],
                           (values-anchor['offset_mm'])/anchor['scale_mm'])
            constraints.append(distance)
        objective, target = None, None
        if feasible:
            values = np.array([self.objective_observation(o) for o in selected])
            mean, scale = self.objective_standardization(values)
            target = (min(self.qualified_objective(o) for o in feasible)-mean)/scale
            objective = GP(self.x.shape[1],likelihood='noiseless',**self.options)
            self.fit_model('objective',objective,[o['index'] for o in selected],(values-mean)/scale)
        models = ([objective] if objective is not None else [])+constraints

        def probabilities(pred, grad=False):
            if solver is None:
                pk, gk = np.full(len(pred),.5), np.zeros_like(pred)
            elif grad:
                pk, gk = solver.pi(pred,compute_grad=True)
            else:
                pk = solver.pi(pred,compute_grad=False)
            if distance is None:
                pc, gc = np.full(len(pred),.5), np.zeros_like(pred)
            else:
                if grad:
                    mu,var,gmu,gvar = distance.predict(pred,compute_grad=True)
                else:
                    mu,var = distance.predict(pred)
                sd = np.sqrt(np.maximum(var,1e-18))
                z = (mu-threshold)/sd
                pc = norm.cdf(z)
                if grad:
                    gc = norm.pdf(z)[:,None]*(gmu/sd[:,None] -
                        ((mu-threshold)/(2*sd**3)*(var>1e-18))[:,None]*gvar)
            if grad:
                return pk*pc,gk*pc[:,None]+gc*pk[:,None]
            return pk*pc

        def evaluate(points, grad=False):
            pred = np.atleast_2d(np.asarray(points,dtype=float))
            if pred.shape[1]!=self.x.shape[1] or not np.all(np.isfinite(pred)) or np.any((pred<0)|(pred>1)):
                raise ValueError('Acquisition input outside fixed unit box')
            if grad and len(pred)!=1:
                raise ValueError('Gradient evaluates one optimizer point at a time')
            def single_state():
                if not grad:
                    probability = probabilities(pred)
                    if objective is None:
                        return probability
                    view = SimpleNamespace(values=np.array([target]),predict=objective.predict)
                    return compute_ei(view,pred,compute_grad=False)*probability
                probability, probability_grad = probabilities(pred,True)
                if objective is None:
                    return probability, probability_grad
                # Same incumbent correction as feasible_target_ei, with the
                # author's existing analytic EI gradient instead of refitting.
                view = SimpleNamespace(values=np.array([target]),predict=objective.predict)
                ei,gei = compute_ei(view,pred,compute_grad=True)
                return (np.atleast_1d(ei)*probability,
                        gei.reshape(1,-1)*probability[:,None]+probability_grad*ei)
            answer = average(models,single_state) if models else single_state()
            arrays = answer if isinstance(answer,(tuple,list)) else (answer,)
            if any(not np.all(np.isfinite(a)) for a in arrays):
                raise FloatingPointError('Nonfinite continuous CEI/gradient; no silent fallback')
            return answer

        diagnostic = dict(after_queries=len(obs),solver_indices=[o['index'] for o in solver_rows],
            clearance_indices=[o['index'] for o in distance_rows],
            objective_indices=[o['index'] for o in selected],
            added_clearance_indices=[o['index'] for o in selected if not o['success']])
        diagnostic.update(objective_name=self.objective_name,
            qualified_incumbent=min((self.qualified_objective(o) for o in feasible),default=None))
        return evaluate, diagnostic

    def _unseen(self, point):
        queried = self.x[[o['index'] for o in self.state['observations']]]
        return not len(queried) or np.min(np.max(np.abs(queried-point),axis=1))>self.configuration['duplicate_tolerance']

    def ask(self):
        if self.pending is not None:
            raise RuntimeError('tell_outcome required before ask')
        if len(self.state['observations'])<self.initial_points:
            index = super().ask()
            return self.caps[index].tolist()
        if not self.active.any():
            raise StopIteration('Zero-dimensional continuous box')
        started = time.monotonic()
        evaluate, diagnostic = self.fit_acquisition()
        fit_seconds = time.monotonic()-started
        started = time.monotonic()
        sobol_seed = stable_seed(self.seed,'continuous_sobol',len(self.state['observations']))
        screen = qmc.Sobol(self.x.shape[1],scramble=True,seed=sobol_seed).random_base2(
            int(np.log2(self.configuration['sobol_points'])))
        screen = np.array([p for p in screen if self._unseen(p)])
        if not len(screen):
            raise RuntimeError('No distinct Sobol point; refusing an unrecorded stop/fallback')
        scores = evaluate(screen)
        order = np.argsort(-scores,kind='stable')
        best_point,best_score = screen[order[0]].copy(),float(scores[order[0]])
        restart_records = []
        for index in order[:self.configuration['restarts']]:
            def objective(point):
                value,gradient = evaluate(point,True)
                return -float(value[0]),-gradient[0]
            point,negative_score,info = fmin_l_bfgs_b(objective,screen[index],
                bounds=[(0.,1.)]*self.x.shape[1], maxiter=self.configuration['optimizer_maxiter'],
                factr=self.configuration['optimizer_factr'],pgtol=self.configuration['optimizer_pgtol'],
                maxls=self.configuration['optimizer_maxls'])
            score = float(evaluate(point)[0])
            restart_records.append(dict(initial=screen[index].tolist(),optimized=point.tolist(),
                score=score,iterations=int(info['nit']),function_calls=int(info['funcalls']),
                warnflag=int(info['warnflag']),task=str(info['task'])))
            if score>best_score and self._unseen(point):
                best_point,best_score = point.copy(),score
        caps = np.zeros(self.coordinate_count)
        caps[self.active] = best_point*self.maximum[self.active]
        # Use the representable physical coordinate both for prediction and
        # replay; never round to a finer finite grid.
        unit = caps[self.active]/self.maximum[self.active]
        if not self._unseen(unit):
            raise RuntimeError('Selected coordinate duplicates an observed point')
        index = len(self.caps)
        self.caps = np.vstack((self.caps,caps))
        self.x = np.vstack((self.x,unit))
        self.state['continuous_points'] = self.caps.tolist()
        diagnostic.update(sobol_seed=sobol_seed,screened_points=len(screen),
            selected_caps_deg=caps.tolist(),selected_unit=unit.tolist(),
            selected_cei=float(evaluate(unit)[0]),restarts=restart_records)
        self.state['diagnostics'].append(diagnostic)
        self.pending = (index,dict(acquisition=diagnostic['selected_cei'],probability_feasible=None))
        self.last_timing = dict(fit_seconds=fit_seconds,acquisition_seconds=time.monotonic()-started)
        return caps.tolist()

    def tell_outcome(self,caps,row):
        if self.pending is None or list(caps)!=self.caps[self.pending[0]].tolist():
            raise ValueError('Outcome differs from requested continuous coordinate')
        super().tell_outcome(self.pending[0],row)


class ContinuousPrePostT1Search(ContinuousT1Search):
    """Identical T1 inference/acquisition on concatenated PRE/POST coordinates.

    The inherited checkpoint key ``pre_caps_deg`` is a generic search vector
    here (12 entries). Physical boxes are stored separately as
    ``actual_pre_caps_deg`` and ``actual_post_caps_deg`` by the experiment.
    No robot execution implementation is introduced by this class.
    """

    coordinate_count = 12

"""Ordinary continuous CBO: qualified speed GP * final-success GP classifier.

Coordinate acquisition optimization is shared with the completed continuous T1.
Neither failure velocities nor clearance distances enter either model.
"""
from types import SimpleNamespace

import numpy as np

from benchmark_paper_cbo_clearance_only import ClearanceOnlySearch
from continuous_t1_search import ContinuousT1Search, CONTINUOUS_CACHE, load_gradient_author


class ContinuousCBOSearch(ClearanceOnlySearch):
    def __init__(self,maximum_caps,seed,*,initial_caps,sobol_points=1024,restarts=8,
                 optimizer_maxiter=100,duplicate_tolerance=1e-8,**kwargs):
        maximum = np.asarray(maximum_caps,dtype=float)
        initial = np.asarray(initial_caps,dtype=float)
        if (maximum.shape!=(6,) or not np.all(np.isfinite(maximum))
                or np.any((maximum<0)|(maximum>30))):
            raise ValueError('Require finite six-dimensional 0..30 bounds')
        if (initial.ndim!=2 or initial.shape[1]!=6 or not np.all(np.isfinite(initial))
                or np.any(initial<0) or np.any(initial>maximum)
                or not np.any(np.all(initial==0,axis=1))
                or not np.any(np.all(initial==maximum,axis=1))):
            raise ValueError('Initial design must contain both fixed endpoints')
        if (sobol_points<2 or sobol_points & (sobol_points-1) or not 1<=restarts<=sobol_points
                or optimizer_maxiter<1 or duplicate_tolerance<=0):
            raise ValueError('Invalid continuous acquisition settings')
        kwargs.setdefault('cache',CONTINUOUS_CACHE)
        super().__init__(sorted(initial.tolist()),seed,initial_caps=initial.tolist(),retain=False,
                         reburn=False,objective_normalization='initial_feasible',**kwargs)
        self.maximum,self.active,self.seed = maximum,maximum>0,seed
        if 'three_model_configuration' in self.state:
            raise ValueError('Cannot resume a T1 checkpoint as ordinary CBO')
        self.configuration = dict(maximum_caps=maximum.tolist(),sobol_points=sobol_points,
            restarts=restarts,optimizer_maxiter=optimizer_maxiter,duplicate_tolerance=duplicate_tolerance,
            optimizer_factr=1e7,optimizer_pgtol=1e-8,optimizer_maxls=20,
            selection='seeded Sobol screening + multistart L-BFGS-B; retain best screened point',
            method='ordinary_CEI',objective='qualified velocities only',constraint='final success only')
        old = self.state.get('continuous_configuration')
        if old is not None and old!=self.configuration:
            raise ValueError('Changed ordinary continuous configuration')
        if old is None and self.state['observations']:
            raise ValueError('Cannot migrate a different search checkpoint')
        self.state['continuous_configuration'] = self.configuration
        points = self.state.setdefault('continuous_points',self.caps.tolist())
        if points[:len(initial)]!=self.caps.tolist():
            raise ValueError('Changed initial coordinate registration')
        self.caps = np.asarray(points,dtype=float)
        if (self.caps.shape[1]!=6 or not np.all(np.isfinite(self.caps))
                or np.any(self.caps<0) or np.any(self.caps>maximum)
                or len(self.caps)!=max(len(initial),len(self.state['observations']))):
            raise ValueError('Invalid saved coordinates')
        self.x = self.caps[:,self.active]/maximum[self.active]
        for row in self.state['observations']:
            if row['pre_caps_deg']!=self.caps[row['index']].tolist():
                raise ValueError('Changed saved observation coordinate')
        self.last_timing = dict(fit_seconds=0.,acquisition_seconds=0.)

    _unseen = ContinuousT1Search._unseen

    def ask(self):
        if self.pending is not None:
            raise RuntimeError('tell_outcome required before ask')
        if len(self.state['observations'])<self.initial_points:
            index = super().ask()
            return self.caps[index].tolist()
        # Reuse the frozen optimizer exactly. Its initial branch (which uses
        # T1's super()) is handled above; the adaptive path has no T1 model use.
        return ContinuousT1Search.ask(self)

    def tell_outcome(self,caps,row):
        if self.pending is None or list(caps)!=self.caps[self.pending[0]].tolist():
            raise ValueError('Outcome differs from pending coordinate')
        super().tell_outcome(self.pending[0],row)

    def fit_acquisition(self):
        GP,GPClassifier,average,compute_ei = load_gradient_author(self.cache)
        obs = self.state['observations']
        feasible = [o for o in obs if o['success']]
        constraint = GPClassifier(self.x.shape[1],likelihood='step',**self.options)
        self.fit_model('constraint',constraint,[o['index'] for o in obs],
                       np.array([float(o['success']) for o in obs]))
        objective,target = None,None
        if feasible:
            values = np.array([o['velocity_rad_s'] for o in feasible])
            mean,scale = self.objective_standardization(values)
            target = (values.min()-mean)/scale
            objective = GP(self.x.shape[1],likelihood='noiseless',**self.options)
            self.fit_model('objective',objective,[o['index'] for o in feasible],(values-mean)/scale)
        models = ([objective] if objective is not None else [])+[constraint]

        def evaluate(points,grad=False):
            pred = np.atleast_2d(np.asarray(points,dtype=float))
            if (pred.shape[1]!=self.x.shape[1] or not np.all(np.isfinite(pred))
                    or np.any((pred<0)|(pred>1)) or (grad and len(pred)!=1)):
                raise ValueError('Invalid fixed-unit-box prediction coordinates')
            def single_state():
                if not grad:
                    probability = constraint.pi(pred,compute_grad=False)
                    if objective is None:
                        return probability
                    view = SimpleNamespace(values=np.array([target]),predict=objective.predict)
                    return compute_ei(view,pred,compute_grad=False)*probability
                probability,gp = constraint.pi(pred,compute_grad=True)
                if objective is None:
                    return probability,gp
                view = SimpleNamespace(values=np.array([target]),predict=objective.predict)
                ei,gei = compute_ei(view,pred,compute_grad=True)
                return np.atleast_1d(ei)*probability,gei.reshape(1,-1)*probability[:,None]+gp*ei
            result = average(models,single_state)
            arrays = result if isinstance(result,(tuple,list)) else (result,)
            if any(not np.all(np.isfinite(x)) for x in arrays):
                raise FloatingPointError('Nonfinite ordinary CEI/gradient')
            return result
        return evaluate,dict(after_queries=len(obs),constraint_indices=[o['index'] for o in obs],
            objective_indices=[o['index'] for o in feasible],clearance_indices=[],
            solver_indices=[],added_clearance_indices=[])

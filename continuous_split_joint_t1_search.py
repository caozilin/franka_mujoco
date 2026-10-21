"""Composite J expected improvement from independent velocity/release GPs.

Existing T1 admissibility/clearance inference and continuous ask/tell are reused.
The scalarized Gaussian posterior is exact conditional on independent outputs
and each hyperparameter state; no EI(V)+EI(R) heuristic is used.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

from benchmark_paper_cbo import stable_seed
from continuous_joint_t1_search import ContinuousJointT1Search
from continuous_t1_search import load_gradient_author


def pre_post_peaks(angular, complete):
    """Peak over PRE frames plus peak over POST frames, never prefix metrics."""
    if not complete:
        return dict(pre_peak_release_deg=None, post_peak_release_deg=None, rotation_release_deg=None)
    if not angular['trajectory_complete'] or angular['sampling_stride'] != 1:
        raise ValueError('Complete dense recording required for PRE+POST peaks')
    peaks = []
    for stage in ('pregrasp','postgrasp'):
        values = []
        for subtask in angular['subtasks']:
            stat = subtask[stage]; value = stat['peak_angle_deg']
            if stat['samples']:
                if value is None or not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid complete stage peak')
                values.append(value)
            elif value is not None:
                raise ValueError('Unsampled stage cannot have a peak')
        peaks.append(max(values, default=0.))
    return dict(pre_peak_release_deg=peaks[0], post_peak_release_deg=peaks[1],
        rotation_release_deg=peaks[0]+peaks[1])


def scalarized_prediction(velocity, release, pred, *, reference, weight, scale=30., grad=False):
    """Physical posterior moments/gradients of V/reference + weight*R/scale."""
    a, b = 1/reference, weight/scale
    vp = velocity(pred, grad)
    if b == 0:
        if grad: return a*vp[0], a*a*vp[1], a*vp[2], a*a*vp[3]
        return a*vp[0], a*a*vp[1]
    rp = release(pred, grad)
    if grad:
        return a*vp[0]+b*rp[0], a*a*vp[1]+b*b*rp[1], a*vp[2]+b*rp[2], a*a*vp[3]+b*b*rp[3]
    return a*vp[0]+b*rp[0], a*a*vp[1]+b*b*rp[1]


class ContinuousSplitJointT1Search(ContinuousJointT1Search):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        config = dict(objectives=['velocity_rad_s','rotation_release_deg'],
            scalarization='independent Gaussian weighted sum; CEI on J',
            normalization='separate frozen initial qualified anchors', release_fallback_scale_deg=1.)
        old = self.state.get('split_objective_configuration')
        if old is None and self.state['observations']:
            raise ValueError('Cannot migrate direct-J checkpoint into split-J search')
        if old is not None and old != config:
            raise ValueError('Changed split objective configuration')
        self.state['split_objective_configuration'] = config
        self.state.setdefault('release_hypers',None)
        self.state['model_rng'].setdefault('release',
            np.random.RandomState(stable_seed(self.seed,'paired_model','release')).get_state())
        self.freeze_release_normalization()

    def freeze_release_normalization(self):
        rows = self.state['observations']; saved = self.state.get('release_normalization')
        if len(rows) < self.initial_points:
            if saved is not None: raise ValueError('Release anchor frozen prematurely')
            return
        initial = rows[:self.initial_points]; qualified = [r for r in initial if r['success']]
        values = np.asarray([r['rotation_release_deg'] for r in qualified],dtype=float)
        offset = float(values.mean()) if len(values) else 0.
        std = float(values.std()) if len(values) else 0.
        anchor = dict(offset_deg=offset, scale_deg=std if std>1e-12 else 1.,
            anchor_indices=[r['index'] for r in initial], qualified_anchor_indices=[r['index'] for r in qualified])
        if saved is not None and saved != anchor: raise ValueError('Changed release normalization')
        self.state['release_normalization'] = anchor

    def tell_outcome(self,caps,row):
        if row['trajectory_complete'] and 'pre_peak_release_deg' in row:
            if row['rotation_release_deg'] != row['pre_peak_release_deg']+row['post_peak_release_deg']:
                raise ValueError('R must equal actual PRE peak plus POST peak')
        super().tell_outcome(caps,row)
        self.freeze_release_normalization()

    def fit_acquisition(self):
        GP, GPClassifier, average, compute_ei = load_gradient_author(self.cache)
        obs = self.state['observations']; solver_rows = [r for r in obs if r['solver_pass'] is not None]
        distance_rows = [r for r in obs if r['trajectory_complete']]
        selected = self.selected_objective_rows(obs); feasible = [r for r in obs if r['success']]
        solver = distance = velocity = release = None; models = []
        if solver_rows:
            solver = GPClassifier(self.x.shape[1],likelihood='step',**self.options)
            self.fit_model('constraint',solver,[r['index'] for r in solver_rows],
                np.array([float(r['solver_pass']) for r in solver_rows])); models.append(solver)
        self._freeze_clearance_normalization(); ca = self.state['clearance_normalization']
        threshold = (self.clearance_m*1000-ca['offset_mm'])/ca['scale_mm']
        if distance_rows:
            distance = GP(self.x.shape[1],likelihood='noiseless',**self.options)
            self.fit_model('clearance',distance,[r['index'] for r in distance_rows],
                (np.array([r['minimum_clearance_m']*1000 for r in distance_rows])-ca['offset_mm'])/ca['scale_mm'])
            models.append(distance)
        self._freeze_objective_normalization(); self.freeze_release_normalization()
        va = self.state['objective_normalization']; ra = self.state['release_normalization']
        weight = self.joint_configuration['release_weight']
        if feasible:
            velocity = GP(self.x.shape[1],likelihood='noiseless',**self.options)
            self.fit_model('objective',velocity,[r['index'] for r in selected],
                (np.array([r['observed_velocity_rad_s'] for r in selected])-va['offset_rad_s'])/va['scale_rad_s'])
            models.insert(0,velocity)
            if weight > 0:
                release = GP(self.x.shape[1],likelihood='noiseless',**self.options)
                self.fit_model('release',release,[r['index'] for r in selected],
                    (np.array([r['rotation_release_deg'] for r in selected])-ra['offset_deg'])/ra['scale_deg'])
                models.insert(1,release)
        target = min((r['joint_score'] for r in feasible),default=None)

        def physical(model, offset, scale):
            def predict(points, grad):
                answer = model.predict(points,compute_grad=grad)
                if grad: return scale*answer[0]+offset, scale*scale*answer[1], scale*answer[2], scale*scale*answer[3]
                return scale*answer[0]+offset, scale*scale*answer[1]
            return predict

        def joint_predict(points,compute_grad=False):
            return scalarized_prediction(physical(velocity,va['offset_rad_s'],va['scale_rad_s']),
                physical(release,ra['offset_deg'],ra['scale_deg']) if release is not None else None,
                points,reference=self.joint_configuration['velocity_reference_rad_s'],weight=weight,
                scale=self.joint_configuration['release_scale_deg'],grad=compute_grad)

        def probability(points, grad):
            if solver is None: pk,gk = np.full(len(points),.5),np.zeros_like(points)
            elif grad: pk,gk = solver.pi(points,compute_grad=True)
            else: pk = solver.pi(points,compute_grad=False)
            if distance is None: pc,gc = np.full(len(points),.5),np.zeros_like(points)
            else:
                if grad: mu,var,gmu,gvar = distance.predict(points,compute_grad=True)
                else: mu,var = distance.predict(points)
                sd = np.sqrt(np.maximum(var,1e-18)); z = (mu-threshold)/sd; pc = norm.cdf(z)
                if grad: gc = norm.pdf(z)[:,None]*(gmu/sd[:,None]-((mu-threshold)/(2*sd**3)*(var>1e-18))[:,None]*gvar)
            if grad: return pk*pc,gk*pc[:,None]+gc*pk[:,None]
            return pk*pc

        def evaluate(points, grad=False):
            points = np.atleast_2d(np.asarray(points,dtype=float))
            if (points.shape[1]!=self.x.shape[1] or not np.all(np.isfinite(points)) or
                np.any((points<0)|(points>1)) or (grad and len(points)!=1)):
                raise ValueError('Invalid split CEI input')
            def single_state():
                if not grad:
                    p = probability(points,False)
                    if velocity is None: return p
                    view = SimpleNamespace(values=np.array([target]),predict=joint_predict)
                    return compute_ei(view,points,compute_grad=False)*p
                p,gp = probability(points,True)
                if velocity is None: return p,gp
                view = SimpleNamespace(values=np.array([target]),predict=joint_predict)
                ei,gei = compute_ei(view,points,compute_grad=True)
                return np.atleast_1d(ei)*p,gei.reshape(1,-1)*p[:,None]+gp*ei
            answer = average(models,single_state) if models else single_state()
            if any(not np.all(np.isfinite(a)) for a in (answer if isinstance(answer,(tuple,list)) else (answer,))):
                raise FloatingPointError('Nonfinite split-objective CEI')
            return answer

        indices = [r['index'] for r in selected]
        diagnostic = dict(after_queries=len(obs),solver_indices=[r['index'] for r in solver_rows],
            clearance_indices=[r['index'] for r in distance_rows],objective_indices=indices,
            velocity_indices=indices,release_indices=indices if release is not None else [],
            added_clearance_indices=[r['index'] for r in selected if not r['success']],
            objective_name='joint_score',qualified_incumbent=target,
            objective_models='independent V and PRE+POST actual peak R',covariance_V_R=0.,
            reference_velocity_rad_s=self.joint_configuration['velocity_reference_rad_s'],release_weight=weight)
        return evaluate,diagnostic

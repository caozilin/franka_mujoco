"""SCBO search policy (Eriksson & Poloczek, AISTATS 2021), no rollout code.

NumPy/SciPy exact ARD Matern-5/2 GP implementation, maximum likelihood fits.
Paper: Gaussian-copula objective, bilog continuous constraints, hypercube trust
region, constrained *joint* Thompson sampling, paper supplement defaults.
Project adaptation: signed binary complete-kinematics constraint; omit genuinely
undefined objective/clearance at incomplete solves. All data remain available
within the current trust-region run, including the imported sequential history.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, qmc, rankdata

from benchmark_paper_cbo import stable_seed


def gaussian_copula(values):
    values=np.asarray(values,float)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Require finite objective observations')
    return norm.ppf((rankdata(values,method='average')-.5)/len(values))


def bilog(values):
    values=np.asarray(values,float)
    return np.sign(values)*np.log1p(np.abs(values))


def matern52(x,y,log_lengths,log_variance):
    lengths=np.exp(log_lengths)
    r=cdist(np.asarray(x)/lengths,np.asarray(y)/lengths)
    a=np.sqrt(5.)*r
    return np.exp(log_variance)*(1+a+a*a/3)*np.exp(-a)


class ExactGP:
    """Deterministic exact GP: ARD Matern-5/2, constant mean, fitted small noise.

    Bounds match the commonly used SCBO/TuRBO reference implementation for
    lengthscales and likelihood noise. Standardization is inverted for sampling
    constraints, so zero remains the physical feasibility threshold.
    """
    def __init__(self,x,y,theta=None,maxiter=100):
        self.x=np.asarray(x,float); y=np.asarray(y,float)
        n,d=self.x.shape
        if len(y)!=n or not n or not np.isfinite(self.x).all() or not np.isfinite(y).all():
            raise ValueError('Invalid GP training data')
        self.offset=float(y.mean());std=float(y.std());self.scale=std if std>1e-8 else 1.
        self.y=(y-self.offset)/self.scale
        self.jitter=1e-10
        self.squared_differences=(self.x[:,None,:]-self.x[None,:,:])**2
        self.bounds=[(math.log(.005),math.log(4.))]*d+[
            (math.log(1e-5),math.log(100.)),(math.log(1e-8),math.log(1e-3)),(-10.,10.)]
        initial=np.r_[np.full(d,math.log(.2)),0.,math.log(1e-5),0.] if theta is None else np.asarray(theta,float)
        if initial.shape!=(d+3,):raise ValueError('Changed GP dimensionality')
        initial=np.clip(initial,np.array(self.bounds)[:,0],np.array(self.bounds)[:,1])
        result=minimize(self.nll,initial,jac=True,method='L-BFGS-B',bounds=self.bounds,
            options=dict(maxiter=maxiter,ftol=1e-9,gtol=1e-6,maxls=30))
        # Reaching the fit iteration cap is recorded, not hidden as convergence.
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise FloatingPointError('Nonfinite GP fit')
        self.theta=result.x
        k=matern52(self.x,self.x,self.theta[:d],self.theta[d])
        k.flat[::n+1]+=np.exp(self.theta[d+1])+self.jitter
        self.factor=cho_factor(k,lower=True,check_finite=False)
        self.alpha=cho_solve(self.factor,self.y-self.theta[-1],check_finite=False)
        self.fit_diagnostic=dict(success=bool(result.success),message=str(result.message),
            iterations=int(result.nit),negative_log_likelihood=float(result.fun),
            theta=self.theta.tolist(),offset=self.offset,scale=self.scale)

    def nll(self,theta):
        n,d=self.x.shape
        scaled=self.squared_differences/np.exp(2*theta[:d])
        r=np.sqrt(np.sum(scaled,axis=2));a=np.sqrt(5.)*r;e=np.exp(-a)
        kernel=np.exp(theta[d])*(1+a+a*a/3)*e
        noise=np.exp(theta[d+1]);k=kernel.copy();k.flat[::n+1]+=noise+self.jitter
        factor=cho_factor(k,lower=True,check_finite=False)
        residual=self.y-theta[-1];alpha=cho_solve(factor,residual,check_finite=False)
        value=.5*residual@alpha+np.log(np.diag(factor[0])).sum()+.5*n*np.log(2*np.pi)
        weight=cho_solve(factor,np.eye(n),check_finite=False)-np.outer(alpha,alpha)
        derivative=(5./3)*np.exp(theta[d])*(1+a)*e
        gradient=np.r_[.5*np.einsum('ij,ij,ijk->k',weight,derivative,scaled),
            .5*np.sum(weight*kernel),.5*noise*np.trace(weight),-alpha.sum()]
        return float(value),gradient

    def posterior(self,points):
        points=np.asarray(points,float);d=self.x.shape[1]
        cross=matern52(self.x,points,self.theta[:d],self.theta[d])
        mean=self.theta[-1]+cross.T@self.alpha
        solved=solve_triangular(self.factor[0],cross,lower=True,check_finite=False)
        covariance=matern52(points,points,self.theta[:d],self.theta[d])-solved.T@solved
        return self.offset+self.scale*mean,self.scale**2*((covariance+covariance.T)/2)

    def sample(self,points,rng):
        mean,covariance=self.posterior(points)
        # Joint function draw, not independent marginal draws at each candidate.
        jitter=max(self.scale**2*1e-10,1e-18)
        for _ in range(7):
            matrix=covariance.copy();matrix.flat[::len(matrix)+1]+=jitter
            try:
                factor=cholesky(matrix,lower=True,check_finite=False)
                return mean+factor@rng.standard_normal(len(mean)),jitter
            except np.linalg.LinAlgError:jitter*=10
        raise np.linalg.LinAlgError('Joint posterior covariance not positive definite')


def select_constrained(objective,constraints):
    objective=np.asarray(objective,float);constraints=np.asarray(constraints,float)
    feasible=np.all(constraints<=0,axis=1)
    if feasible.any():
        indices=np.flatnonzero(feasible)
        return int(indices[np.argmin(objective[indices])]),int(feasible.sum())
    violation=np.maximum(constraints,0).sum(axis=1)
    return int(np.lexsort((np.arange(len(objective)),objective,violation))[0]),0


class SCBOJointSearch:
    def __init__(self,maximum,seed,history,*,state=None,gp_maxiter=100):
        self.maximum=np.asarray(maximum,float);self.active=np.flatnonzero(self.maximum>0)
        if self.maximum.shape!=(12,) or not np.isin(self.maximum,[0.,30.]).all() or not len(self.active):
            raise ValueError('Require nonempty declared 12D 0/30 domain')
        self.seed=int(seed);self.gp_maxiter=int(gp_maxiter);d=len(self.active)
        self.configuration=dict(maximum=self.maximum.tolist(),seed=self.seed,gp_maxiter=self.gp_maxiter,
            candidate_count=min(200*d,5000),success_tolerance=max(3,math.ceil(d/10)),
            failure_tolerance=d,length_initial=.8,length_min=2**-7,length_max=1.6,
            perturbation_probability=min(1.,20/d),batch_size=1,
            noise_bounds=[1e-8,1e-3],lengthscale_bounds=[.005,4.],
            gp='exact ARD Matern52 MLE; small fitted noise; no horseshoe prior',
            constraint='binary complete-kinematics +/-1 GP; bilog(5-clearance_mm) GP',
            restart='fresh Sobol design; no previous-region model data; keep global incumbent')
        if state is None:
            rows=deepcopy(history)
            for i,row in enumerate(rows):row.update(index=i,query_index=i)
            self.state=dict(configuration=self.configuration,observations=rows,initial_queries=len(rows),
                region_start=0,region=0,length=.8,success_counter=0,failure_counter=0,
                diagnostics=[],hypers={},restart_remaining=0)
        else:
            self.state=deepcopy(state)
            if self.state['configuration']!=self.configuration:raise ValueError('Changed SCBO configuration')
            if self.state['observations'][:len(history)]!=[dict(r,index=i,query_index=i) for i,r in enumerate(history)]:
                raise ValueError('Changed imported SCBO history')
        self.pending=None;self.last_timing={}
        self._validate_rows(self.state['observations'])

    def _validate_rows(self,rows):
        for r in rows:
            coords=r['actual_pre_caps_deg']+r['actual_post_caps_deg']
            if len(coords)!=12 or not np.isfinite(coords).all() or np.any(np.array(coords)<0) or np.any(np.array(coords)>self.maximum):
                raise ValueError('Invalid physical coordinates')
            complete=r['trajectory_complete']
            if bool(r['solver_pass'])!=complete:raise ValueError('Invalid complete-kinematics label')
            if complete:
                if (r['observed_velocity_rad_s'] is None or r['minimum_clearance_m'] is None
                        or not np.isfinite([r['observed_velocity_rad_s'],r['minimum_clearance_m']]).all()
                        or r['other_pass'] is not True
                        or r['success']!=(r['minimum_clearance_m']>=.005)):
                    raise ValueError('Invalid complete objective/clearance')
            elif r['observed_velocity_rad_s'] is not None or r['minimum_clearance_m'] is not None or r['success']:
                raise ValueError('Do not fabricate incomplete objective/clearance')

    def _center(self):
        rows=self.state['observations'][self.state['region_start']:]
        feasible=[r for r in rows if r['success']]
        if feasible:return min(feasible,key=lambda r:(r['velocity_rad_s'],r['index']))
        return min(rows,key=lambda r:(self._violation(r),r.get('observed_velocity_rad_s') or float('inf'),r['index']))

    @staticmethod
    def _violation(row):
        if not row['trajectory_complete']:return float('inf')
        return float(max(bilog(5.-row['minimum_clearance_m']*1000),0.))

    def ask(self):
        if self.pending is not None:raise RuntimeError('Tell required before ask')
        rows=self.state['observations'];n=len(rows);d=len(self.active)
        start=time.monotonic()
        if self.state['restart_remaining']:
            engine=qmc.Sobol(d,scramble=True,seed=stable_seed(self.seed,'restart',self.state['region']))
            position=2*d-self.state['restart_remaining'];engine.fast_forward(position) if position else None
            point=engine.random(1)[0]
            caps=np.zeros(12);caps[self.active]=point*self.maximum[self.active]
            self.pending=caps.tolist();self.last_timing=dict(fit_seconds=0.,acquisition_seconds=time.monotonic()-start)
            self.pending_diagnostic=dict(after_queries=n,restart_design=True,region=self.state['region'])
            return self.pending
        selected=rows[self.state['region_start']:];center=self._center()
        center_x=np.array(center['actual_pre_caps_deg']+center['actual_post_caps_deg'])[self.active]/self.maximum[self.active]
        lower=np.maximum(0,center_x-self.state['length']/2);upper=np.minimum(1,center_x+self.state['length']/2)
        complete=[r for r in selected if r['trajectory_complete']]
        datasets=dict(objective=(complete,gaussian_copula([r['observed_velocity_rad_s'] for r in complete]) if complete else []),
            solver=(selected,[-1. if r['solver_pass'] else 1. for r in selected]),
            clearance=(complete,bilog([5.-1000*r['minimum_clearance_m'] for r in complete])))
        models={};fits={};indices={}
        for name,(training,values) in datasets.items():
            indices[name]=[r['index'] for r in training]
            if not training:continue
            x=np.array([r['actual_pre_caps_deg']+r['actual_post_caps_deg'] for r in training])[:,self.active]/self.maximum[self.active]
            gp=ExactGP(x,values,self.state['hypers'].get(name),self.gp_maxiter)
            models[name]=gp;fits[name]=gp.fit_diagnostic;self.state['hypers'][name]=gp.theta.tolist()
        fit_seconds=time.monotonic()-start;start=time.monotonic()
        rng=np.random.default_rng(stable_seed(self.seed,'scbo_sampling',n,self.state['region']))
        r=self.configuration['candidate_count'];engine=qmc.Sobol(d,scramble=True,seed=stable_seed(self.seed,'scbo_candidates',n))
        unit=engine.random_base2(math.ceil(math.log2(r)))[:r]
        candidates=lower+(upper-lower)*unit
        mask=rng.random((r,d))<self.configuration['perturbation_probability']
        empty=~mask.any(axis=1)
        mask[np.flatnonzero(empty),rng.integers(d,size=int(empty.sum()))]=True
        candidates=np.where(mask,candidates,center_x)
        seen=np.array([r['actual_pre_caps_deg']+r['actual_post_caps_deg'] for r in rows])[:,self.active]/self.maximum[self.active]
        keep=np.ones(len(candidates),bool)
        for observed in seen:keep&=np.max(np.abs(candidates-observed),axis=1)>1e-8
        candidates=candidates[keep]
        if not len(candidates):raise RuntimeError('No distinct SCBO candidate')
        samples={};jitters={}
        for name in ('objective','solver','clearance'):
            if name in models:samples[name],jitters[name]=models[name].sample(candidates,rng)
            else:
                # A fresh region with no complete solves still has a proper
                # zero-mean unit-variance GP prior, not fabricated feedback.
                prior=matern52(candidates,candidates,np.full(d,math.log(.2)),0.)
                prior.flat[::len(prior)+1]+=1e-10
                samples[name]=cholesky(prior,lower=True,check_finite=False)@rng.standard_normal(len(candidates))
                jitters[name]=1e-10
        index,feasible_count=select_constrained(samples['objective'],np.c_[samples['solver'],samples['clearance']])
        point=candidates[index];caps=np.zeros(12);caps[self.active]=point*self.maximum[self.active]
        self.pending=caps.tolist()
        self.pending_diagnostic=dict(after_queries=n,region=self.state['region'],length=self.state['length'],
            center_index=center['index'],lower=lower.tolist(),upper=upper.tolist(),
            candidate_count=len(candidates),sampled_feasible_count=feasible_count,
            objective_indices=indices['objective'],solver_indices=indices['solver'],clearance_indices=indices['clearance'],
            selected_candidate=index,selected_samples={k:float(v[index]) for k,v in samples.items()},
            posterior_jitters=jitters,gp_fits=fits)
        self.last_timing=dict(fit_seconds=fit_seconds,acquisition_seconds=time.monotonic()-start)
        return self.pending

    def tell(self,caps,row):
        if self.pending!=caps:raise ValueError('Feedback does not match pending candidate')
        if caps!=row['actual_pre_caps_deg']+row['actual_post_caps_deg']:raise ValueError('Wrong physical pair')
        self._validate_rows([row])
        old=self._center() if self.state['observations'][self.state['region_start']:] else None
        value=deepcopy(row);i=len(self.state['observations'])
        value.update(index=i,query_index=i,pre_caps_deg=caps,search_caps_deg=caps,
            observation_source='additional_joint_scbo_query')
        self.state['observations'].append(value);self.state['diagnostics'].append(self.pending_diagnostic)
        if self.state['restart_remaining']:
            self.state['restart_remaining']-=1
        else:
            improved=(value['success'] and (not old['success'] or value['velocity_rad_s']<old['velocity_rad_s'])) or (
                not old['success'] and not value['success'] and self._violation(value)<self._violation(old))
            if improved:self.state.update(success_counter=self.state['success_counter']+1,failure_counter=0)
            else:self.state.update(success_counter=0,failure_counter=self.state['failure_counter']+1)
            if self.state['success_counter']>=self.configuration['success_tolerance']:
                self.state.update(length=min(2*self.state['length'],1.6),success_counter=0,failure_counter=0)
            if self.state['failure_counter']>=self.configuration['failure_tolerance']:
                self.state.update(length=self.state['length']/2,success_counter=0,failure_counter=0)
            if self.state['length']<2**-7:
                self.state.update(region=self.state['region']+1,region_start=len(self.state['observations']),
                    length=.8,success_counter=0,failure_counter=0,hypers={},restart_remaining=2*len(self.active))
        self.pending=None

"""Fifth arm T2: unchanged T1 constraints/inference, EI on scalar V+SO(3).

No robot loop and no duplicated acquisition algorithm. Physical velocity and
joint score remain separate fields; only the objective hooks/anchor differ.
"""
from __future__ import annotations

import math

import numpy as np

from continuous_t1_search import ContinuousT1Search
from tasktol.tolerance.metrics import joint_tolerance_score


class ContinuousJointT1Search(ContinuousT1Search):
    objective_name = 'joint_score'

    def __init__(self,*args,velocity_reference_rad_s,release_weight=.03,release_scale_deg=30.,**kwargs):
        # Validate even a zero-dimensional search, without fitting any model.
        joint_tolerance_score(0.,0.,velocity_reference_rad_s=velocity_reference_rad_s,
            release_weight=release_weight,release_scale_deg=release_scale_deg)
        self.joint_configuration=dict(velocity_reference_rad_s=float(velocity_reference_rad_s),
            release_weight=float(release_weight),release_scale_deg=float(release_scale_deg),
            release_definition='sum of per-stage peak principal SO(3) angle',
            objective='V/V_ref + lambda*R_SO3/30deg',
            normalization='initial qualified joint values; frozen; dimensionless')
        super().__init__(*args,**kwargs)
        saved=self.state.get('joint_objective_configuration')
        if saved is None and self.state['observations']:
            raise ValueError('Cannot migrate velocity-only observations into joint search')
        if saved is not None and saved!=self.joint_configuration:
            raise ValueError('Changed joint objective checkpoint configuration')
        self.state['joint_objective_configuration']=self.joint_configuration
        for row in self.state['observations']:
            expected=self.score_outcome(row)
            if any(row.get(k)!=v for k,v in expected.items()):
                raise ValueError('Changed saved joint objective observations')
        self.freeze_joint_normalization()

    def score_outcome(self,row):
        release=row.get('rotation_release_deg')
        if row['trajectory_complete']:
            velocity=row['observed_velocity_rad_s']
            if release is None or velocity is None:
                raise ValueError('Full joint objective requires complete velocity and rotation release')
            value=joint_tolerance_score(velocity,release,**{
                k:self.joint_configuration[k] for k in
                ('velocity_reference_rad_s','release_weight','release_scale_deg')})
        else:
            if release is not None:
                raise ValueError('Partial trajectory cannot supply full SO(3) release')
            value=None
        return dict(observed_joint_score=value,joint_score=value if row['success'] else None)

    def tell_outcome(self,caps,row):
        scored=self.score_outcome(row)
        if any(k in row and row[k]!=v for k,v in scored.items()):
            raise ValueError('Oracle joint score differs from frozen objective')
        super().tell_outcome(caps,row)
        self.state['observations'][-1].update(rotation_release_deg=row.get('rotation_release_deg'),**scored)
        self.freeze_joint_normalization()

    def objective_observation(self,row):
        value=row['observed_joint_score']
        if value is None or not math.isfinite(value):raise ValueError('Missing valid joint GP observation')
        return value

    def qualified_objective(self,row):
        if not row['success'] or row['joint_score'] is None:
            raise ValueError('Joint incumbent must be qualified')
        return row['joint_score']

    def freeze_joint_normalization(self):
        rows=self.state['observations']
        saved=self.state.get('joint_objective_normalization')
        if len(rows)<self.initial_points:
            if saved is not None:raise ValueError('Joint normalization frozen before initial design')
            return
        initial=rows[:self.initial_points];qualified=[r for r in initial if r['success']]
        values=np.asarray([r['joint_score'] for r in qualified],dtype=float)
        offset=float(values.mean()) if len(values) else 0.
        std=float(values.std()) if len(values) else 0.
        anchor=dict(offset=offset,scale=std if std>1e-12 else 1.,
            anchor_indices=[r['index'] for r in initial],qualified_anchor_indices=[r['index'] for r in qualified],
            units='dimensionless',scale_source='initial qualified std' if std>1e-12 else 'fixed one fallback')
        if saved is not None and saved!=anchor:raise ValueError('Changed frozen joint normalization')
        self.state['joint_objective_normalization']=anchor

    def objective_standardization(self,values):
        self.freeze_joint_normalization()
        anchor=self.state.get('joint_objective_normalization')
        if anchor is None:raise RuntimeError('Joint objective needs completed initial design')
        return anchor['offset'],anchor['scale']

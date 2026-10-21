"""Historical-pair initialization for the unchanged continuous joint T1.

Sequential observations need not contain the all-maximum JOINT corner. Only the
initial coordinate registration differs: fitting, CEI, gradients, acquisition
optimization and feedback validation are inherited without modification.
"""
from __future__ import annotations

import numpy as np

from benchmark_three_model_uncensored import FullTableThreeModelSearch
from continuous_t1_search import CONTINUOUS_CACHE, ContinuousPrePostT1Search


class HistoryInitializedJointT1Search(ContinuousPrePostT1Search):
    def __init__(self, maximum_caps, seed, *, initial_caps, sobol_points=1024,
                 restarts=8, optimizer_maxiter=100, duplicate_tolerance=1e-8, **kwargs):
        maximum = np.asarray(maximum_caps, dtype=float)
        initial = np.asarray(initial_caps, dtype=float)
        if (maximum.shape != (12,) or not np.isfinite(maximum).all()
                or np.any((maximum < 0) | (maximum > 30)) or not maximum.any()):
            raise ValueError('Require 12 finite 0..30 bounds with an active dimension')
        if (initial.ndim != 2 or initial.shape[1] != 12 or not len(initial)
                or not np.isfinite(initial).all() or np.any(initial < 0)
                or np.any(initial > maximum) or len(np.unique(initial, axis=0)) != len(initial)):
            raise ValueError('Require nonempty unique historical 12D pairs within the full domain')
        if (sobol_points < 2 or sobol_points & (sobol_points-1)
                or not 1 <= restarts <= sobol_points or optimizer_maxiter < 1
                or not np.isfinite(duplicate_tolerance) or duplicate_tolerance <= 0):
            raise ValueError('Invalid continuous acquisition settings')
        kwargs.setdefault('cache', CONTINUOUS_CACHE)
        # Same base initialization as ContinuousT1Search, without its requirement
        # to have ALREADY observed both full-box endpoints. Never fabricate them.
        FullTableThreeModelSearch.__init__(self, sorted(initial.tolist()), seed,
            initial_caps=initial.tolist(), retain=True, objective_normalization='initial_feasible',
            reburn=False, **kwargs)
        self.maximum, self.active, self.seed = maximum, maximum > 0, seed
        self.configuration = dict(maximum_caps=maximum.tolist(), sobol_points=sobol_points,
            restarts=restarts, optimizer_maxiter=optimizer_maxiter, duplicate_tolerance=duplicate_tolerance,
            optimizer_factr=1e7, optimizer_pgtol=1e-8, optimizer_maxls=20,
            selection='seeded Sobol screening + multistart L-BFGS-B; retain best screened point',
            initialization='observed historical pairs only; full domain need not have observed endpoints')
        old = self.state.get('continuous_configuration')
        if old is not None and old != self.configuration:
            raise ValueError('Changed historical continuous configuration')
        if old is None and self.state['observations']:
            raise ValueError('Cannot migrate an unrelated checkpoint')
        self.state['continuous_configuration'] = self.configuration
        stored = self.state.setdefault('continuous_points', self.caps.tolist())
        if stored[:len(initial)] != self.caps.tolist():
            raise ValueError('Changed historical coordinate registration')
        self.caps = np.asarray(stored, dtype=float)
        if (self.caps.ndim != 2 or self.caps.shape[1] != 12 or not np.isfinite(self.caps).all()
                or np.any(self.caps < 0) or np.any(self.caps > maximum)):
            raise ValueError('Invalid saved continuous coordinates')
        # Normalize by declared bounds, NEVER by the observed historical span.
        self.x = self.caps[:, self.active] / maximum[self.active]
        for row in self.state['observations']:
            if row['pre_caps_deg'] != self.caps[row['index']].tolist():
                raise ValueError('Changed historical observation coordinate')
        if len(self.caps) != max(len(initial), len(self.state['observations'])):
            raise ValueError('Uncommitted historical continuous coordinate')
        self.last_timing = dict(fit_seconds=0., acquisition_seconds=0.)

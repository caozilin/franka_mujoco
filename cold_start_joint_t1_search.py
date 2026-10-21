"""Joint T1 without an upfront endpoint/star design; query1 is a prior tie."""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from benchmark_paper_cbo import stable_seed
from continuous_history_t1_search import HistoryInitializedJointT1Search


def prior_first_caps(maximum_caps, seed):
    maximum = np.asarray(maximum_caps, float)
    if (maximum.shape != (12,) or not np.isfinite(maximum).all()
            or np.any((maximum < 0) | (maximum > 30)) or not maximum.any()):
        raise ValueError('Require an active finite 12D domain within 0..30 degrees')
    active = maximum > 0
    # With no incumbent and no observations, the existing feasibility-only
    # acquisition is spatially constant. Use the first point of its normal
    # deterministic Sobol screen as a stable tie-break, not a fitted optimum.
    sobol_seed = stable_seed(seed, 'continuous_sobol', 0)
    unit = qmc.Sobol(int(active.sum()), scramble=True, seed=sobol_seed).random(1)[0]
    caps = np.zeros(12)
    caps[active] = unit * maximum[active]
    return caps.tolist(), sobol_seed


class ColdStartJointT1Search(HistoryInitializedJointT1Search):
    """One counted cold-start query, followed immediately by unchanged T1.

    The inherited coordinate adapter permits a singleton point without
    requiring either endpoint. Nothing is pre-observed or imported. Its
    internal initial_points=1 counts the unavoidable first query INSIDE the
    total budget; there is no additional initialization budget.
    """
    def __init__(self, maximum_caps, seed, **kwargs):
        if 'initial_caps' in kwargs:
            raise ValueError('Cold-start search has no external initial design')
        first, sobol_seed = prior_first_caps(maximum_caps, seed)
        super().__init__(maximum_caps, seed, initial_caps=[first], **kwargs)
        config = dict(structured_initial_queries=0, bootstrap_queries=1,
            bootstrap_counts_in_total_budget=True, first_caps_deg=first,
            first_sobol_seed=sobol_seed,
            selection='query1 flat-prior tie -> first seeded Sobol; query2 onward unchanged T1',
            normalization='existing initial_feasible singleton rule; 1rad/s and >=1mm scale fallback')
        old = self.state.get('cold_start_configuration')
        if old is not None and old != config:
            raise ValueError('Changed cold-start configuration')
        if old is None and self.state['observations']:
            raise ValueError('Cannot import historical observations into cold start')
        self.state['cold_start_configuration'] = config

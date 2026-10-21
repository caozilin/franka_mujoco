"""Unrounded continuous boxes and deterministic endpoint initialization."""
import math

from tasktol.tolerance.grid import box_corner_initial_caps


def continuous_initial_design(peaks,mask):
    if (len(peaks)!=6 or len(mask)!=3 or any(v not in (0,1) for v in mask)
            or any(not math.isfinite(v) or v<0 for v in peaks)):
        raise ValueError('Require six finite nonnegative peaks and three axis-mask bits')
    maximum = [min(float(v),30.) if mask[i//2] else 0. for i,v in enumerate(peaks)]
    points = box_corner_initial_caps(maximum)
    k = sum(v>0 for v in maximum)
    return dict(measured_peak_directional_deg=list(peaks),maximum_caps_deg=maximum,
        # Historical consumer field name; values are NOT aligned/rounded.
        aligned_maximum_deg=maximum,bounds_policy='raw_peak_cap30_no_rounding',
        effective_dimensions=k,theoretical_initial_count=2+2*k,unique_initial_count=len(points),
        initial_caps_deg=[list(p) for p in points],grid_point_count=None,
        initial_order='zero, maximum, each signed dimension maximum, each signed dimension zero')


def match_initial_observations(design,observations,timings):
    if len(observations)!=len(timings):
        raise ValueError('Initial observations and timings differ in length')
    lookup = {tuple(o['pre_caps_deg']):(o,t) for o,t in zip(observations,timings)}
    rows,costs = [],[]
    for caps in design['initial_caps_deg']:
        # Reuse only exactly matching real evaluations, never relabel an old
        # rounded corner as if it were evaluated at an unrounded coordinate.
        row,timing = lookup.get(tuple(caps),(None,None))
        rows.append(row);costs.append(timing)
    return rows,costs

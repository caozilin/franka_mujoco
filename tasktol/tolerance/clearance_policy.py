"""Frame-aligned baseline-relative clearance; independent of search/rollout code."""
import math

POLICY = "baseline_relative_clearance_v1"
DEFAULT_EPSILON_M = 1e-6


class BaselineUnavailable(ValueError):
    """A complete zero-tolerance kinematic reference could not be obtained."""


def aligned_distances(result, frame_count):
    evaluation = result['evaluation']
    if evaluation['physics_steps'] != 0:
        raise ValueError('Clearance annotation must be FK-only')
    samples = evaluation['robot_table_clearance'].get('samples')
    if samples is None or [s['frame_index'] for s in samples] != list(range(frame_count)):
        raise ValueError('Require every aligned source frame, without truncation or sparse sampling')
    distances = [float(s['distance_m']) for s in samples]
    if not all(math.isfinite(v) for v in distances):
        raise ValueError('Nonfinite clearance observation')
    if not math.isclose(min(distances), evaluation['robot_table_clearance']['distribution']['minimum_m'],
                        abs_tol=1e-12, rel_tol=0):
        raise ValueError('Per-frame clearance differs from aggregate minimum')
    return distances


def make_baseline(result, source_frame_indices, *, minimum_m=.005, epsilon_m=DEFAULT_EPSILON_M):
    if not math.isfinite(minimum_m) or minimum_m < 0 or not math.isfinite(epsilon_m) or epsilon_m < 0:
        raise ValueError('Clearance cap/epsilon must be finite and nonnegative')
    evaluation = result['evaluation']
    if not (evaluation['trajectory_complete'] and evaluation.get('kinematic_feasible_without_table')):
        raise BaselineUnavailable('Zero-tolerance replay lacks complete admissible kinematics; no baseline fabricated')
    indices = list(source_frame_indices)
    if not indices or len(set(indices)) != len(indices) or indices != sorted(indices):
        raise ValueError('Require unique ordered source frame identities')
    distances = aligned_distances(result, len(indices))
    return dict(type=POLICY, minimum_m=minimum_m, epsilon_m=epsilon_m,
                source_frame_indices=indices, baseline_clearance_m=distances,
                required_clearance_m=[min(minimum_m, v) for v in distances])


def relative_feedback(row, result, policy):
    if policy['type'] != POLICY:
        raise ValueError('Unknown relative clearance policy')
    baseline = policy['baseline_clearance_m']
    required = policy['required_clearance_m']
    if required != [min(policy['minimum_m'], v) for v in baseline]:
        raise ValueError('Changed per-frame baseline requirement')
    if len(required) != len(policy['source_frame_indices']) or not math.isfinite(policy['epsilon_m']) or policy['epsilon_m'] < 0:
        raise ValueError('Invalid frozen baseline/epsilon')
    updated = dict(row, clearance_policy=POLICY, baseline_relative_g_m=None,
                   clearance_margin_m=None, clearance_bottleneck_source_frame=None)
    if not row['trajectory_complete']:
        return updated
    distances = aligned_distances(result, len(required))
    margins = [c-r for c, r in zip(distances, required, strict=True)]
    index = min(range(len(margins)), key=margins.__getitem__)
    g = margins[index]
    shifted = g + policy['epsilon_m']
    qualified = shifted >= 0
    updated.update(success=qualified, clearance_pass=qualified,
                   velocity_rad_s=row['observed_velocity_rad_s'] if qualified else None,
                   baseline_relative_g_m=g, clearance_margin_m=shifted,
                   clearance_bottleneck_source_frame=policy['source_frame_indices'][index],
                   reason='kinematic_success' if qualified else 'baseline_relative_clearance')
    return updated

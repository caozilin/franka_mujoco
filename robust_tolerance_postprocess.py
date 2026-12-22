"""Chance-constrained selection and verification for completed CBO histories."""
import math
import numpy as np
import torch
from scipy.optimize import minimize
from torch.quasirandom import SobolEngine
from torch.special import log_ndtr

from benchmark_paper_cbo import stable_seed
from literature_botorch_search import LiteratureJointSearch
from tasktol.counterfactual.runner import COUNTERFACTUAL_CACHE_VERSION

TARGET, RADIUS, CLEARANCE = .95, 5., .005
RELEASE_MARGIN_DEG, CLEARANCE_DROP_M, RELATIVE_TRAVEL = .01, .00001, .001
RAY_FACTORS = (.75, .85, .92)


class TravelPosteriorSearch(LiteratureJointSearch):
    objective_fields = ("observed_joint_travel_rad", "qualified_joint_travel_rad")


def caps(row):
    return list(row["actual_pre_caps_deg"] + row["actual_post_caps_deg"])


def passes(row):
    clearance = row["minimum_clearance_m"]
    return bool(row["solver_pass"] and clearance is not None and clearance >= CLEARANCE)


class ProjectedPosterior:
    def __init__(self, search, seed):
        self.search = search
        self.norm = search.state["normalization"]
        self.active = search.active
        self.maximum = torch.as_tensor(search.maximum[self.active], dtype=torch.double)
        draws = SobolEngine(len(self.active), scramble=True, seed=seed).draw(256, dtype=torch.double)
        self.offsets = RADIUS * (2*draws - 1)
        self.clearance_cutoff = (1000*CLEARANCE-self.norm["clearance_offset_mm"])/self.norm["clearance_scale_mm"]

    def unit(self, raw_caps):
        return torch.as_tensor(np.asarray(raw_caps).reshape(-1, 12)[:, self.active], dtype=torch.double) / self.maximum

    def travel(self, points):
        result = self.search.models["objective"].posterior(points.unsqueeze(-2))
        return (result.mean.flatten() * self.norm["velocity_scale"] + self.norm["velocity_offset"],
                result.variance.flatten().clamp_min(1e-18).sqrt() * self.norm["velocity_scale"])

    def log_failure(self, points):
        raw = points.unsqueeze(-2)*self.maximum + self.offsets
        clipped = torch.minimum(raw.clamp_min(0.), self.maximum)
        inputs = (clipped/self.maximum).reshape(-1, 1, len(self.active))
        clearance = self.search.models["clearance"].posterior(inputs)
        solver = self.search.models["solver"].posterior(inputs)
        z_clearance = ((clearance.mean.flatten()-self.clearance_cutoff)
                     / clearance.variance.flatten().clamp_min(1e-18).sqrt())
        z_solver = solver.mean.flatten()/(1+solver.variance.flatten().clamp_min(0.)).sqrt()
        failure = torch.logaddexp(log_ndtr(-z_solver), log_ndtr(z_solver)+log_ndtr(-z_clearance))
        return failure.reshape(len(points), -1).logsumexp(-1) - math.log(len(self.offsets))


def scores(posterior, points):
    with torch.no_grad():
        points = torch.as_tensor(points, dtype=torch.double)
        means = posterior.travel(points)[0].numpy()
        failure = torch.cat([posterior.log_failure(part) for part in points.split(24)]).numpy()
    if not np.isfinite(means).all() or not np.isfinite(failure).all():
        raise ValueError("Nonfinite CC-GP posterior")
    return means, -np.expm1(failure)


def refine(posterior, start, method):
    """Save the fastest feasible point and highest reliability on every route."""
    best = peak = cached = None
    scale, offset = posterior.norm["velocity_scale"], posterior.norm["velocity_offset"]
    use_grad = method == "SLSQP"

    def evaluate(unit):
        nonlocal cached, best, peak
        if cached is not None and np.array_equal(unit, cached[0]):
            return cached[1]
        raw = np.asarray(unit, dtype=float)
        # COBYLA may query outside its bound constraints. Its GP evaluations
        # are always projected; only the projected, in-domain point is saved.
        x = torch.tensor(raw[None], dtype=torch.double, requires_grad=use_grad)
        point = x.clamp(0., 1.)
        speed = posterior.travel(point)[0][0]
        failure = posterior.log_failure(point)[0]
        safe = -float(np.expm1(failure.detach().item()))
        mu = float(speed.detach().item())
        coord = point.detach().numpy()[0].copy()
        record = (mu, safe, coord)
        if safe >= TARGET and (best is None or mu < best[0]):
            best = record
        if peak is None or (safe, -mu) > (peak[1], -peak[0]):
            peak = record
        objective, constraint = (speed - offset) / scale, np.log1p(-TARGET) - failure
        values = [float(objective.detach()), float(constraint.detach())]
        if use_grad:
            values.extend([torch.autograd.grad(objective, x, retain_graph=True)[0].numpy()[0],
                           torch.autograd.grad(constraint, x)[0].numpy()[0]])
        cached = (raw.copy(), values)
        return values

    constraints = {"type": "ineq", "fun": lambda x: evaluate(x)[1]}
    kwargs = {"options": {"maxiter": 120, "ftol": 1e-10}} if use_grad else {
        "options": {"maxiter": 160, "tol": 1e-6, "catol": 1e-9, "rhobeg": .10}}
    if use_grad:
        kwargs["jac"] = lambda x: evaluate(x)[2]
        constraints["jac"] = lambda x: evaluate(x)[3]
    result = minimize(lambda x: evaluate(x)[0], start, method=method,
                      bounds=[(0., 1.)] * len(start), constraints=constraints, **kwargs)
    end = np.clip(result.x, 0., 1.)
    evaluate(end)
    _, safe = scores(posterior, end[None])
    diag = dict(method=method, status=int(result.status), success=bool(result.success),
                message=str(result.message), endpoint_reliability=float(safe[0]),
                evaluations=int(result.nfev), endpoint_unit=end.tolist(),
                fastest_feasible_unit=None if best is None else best[2].tolist(),
                peak_unit=peak[2].tolist())
    return diag, end, [r[2] for r in (best, peak) if r is not None]


def select(posterior, history, screen_seed):
    observed = posterior.unit([caps(row) for row in history])
    d = len(posterior.active)
    screened = SobolEngine(d, scramble=True, seed=screen_seed).draw(1024, dtype=torch.double)
    pool = torch.cat((screened, observed, *(ratio * observed for ratio in RAY_FACTORS)))
    means, safe = scores(posterior, pool)
    feasible = safe >= TARGET
    order = np.lexsort((np.where(feasible, means, -safe), ~feasible))
    # Preserve feasible-first order across the diversity pass and fill pass.
    starts = []
    for group in (order[feasible[order]], order[~feasible[order]]):
        for separated in (True, False):
            for index in group:
                if len(starts) == 12:
                    break
                point = pool[index].numpy()
                minimum_distance = .10 if separated else 0.
                if all(np.max(np.abs(point - start)) > minimum_distance for start in starts):
                    starts.append(point)
    candidates, routes = [], []
    for index, start in enumerate(starts):
        candidates.append(("start", index, start))
    for index, start in enumerate(starts):
        slsqp, end, visited = refine(posterior, start, "SLSQP")
        candidates.append(("SLSQP", index, end))
        candidates.extend(("SLSQP_cache", index, point) for point in visited)
        route = dict(start_unit=start.tolist(), SLSQP=slsqp, COBYLA=None)
        if slsqp["status"] != 0 or slsqp["endpoint_reliability"] < TARGET:
            cobyla, end, visited = refine(posterior, start, "COBYLA")
            candidates.append(("COBYLA", index, end))
            candidates.extend(("COBYLA_cache", index, point) for point in visited)
            route["COBYLA"] = cobyla
        routes.append(route)
    mu, safe = scores(posterior, np.stack([point for _, _, point in candidates]))
    peak = float(safe.max())
    eligible = np.flatnonzero(safe >= TARGET)
    diagnostics = dict(reliability_peak=peak, routes=routes, optimization_candidates=len(candidates),
                       starts_feasible=int(np.count_nonzero(safe[:len(starts)] >= TARGET)))
    if not len(eligible):
        return dict(diagnostics, caps_deg=None, reliability=None, predicted_travel_rad=None,
                    source="no_95_point", route=None)
    winner = eligible[np.argmin(mu[eligible])]
    source, route, point = candidates[winner]
    physical = np.zeros(12)
    physical[posterior.active] = point * posterior.maximum.numpy()
    return dict(diagnostics, caps_deg=physical.tolist(), reliability=float(safe[winner]),
                predicted_travel_rad=float(mu[winner]), source=source, route=route)



def maximum_release(raw):
    (extrema,) = raw["evaluation"]["sqp_subtask_stage_release_extrema_deg"]
    counts, = raw["evaluation"]["sqp_subtask_stage_release_sample_counts"]
    result = []
    for stage in ("pregrasp", "postgrasp"):
        values = np.column_stack((extrema[stage]["negative"], extrema[stage]["positive"]))
        if values.shape != (3, 2) or not np.isfinite(values).all():
            raise ValueError("Invalid directional release extrema")
        result.extend(values.ravel().tolist() if counts[stage] else [None] * 6)
    return result


def travel(raw):
    return raw["trajectory_kinematics"]["total_joint_travel_rad"]


def postprocess(checkpoint, read_trial, replay):
    """Refit the three posteriors on frozen CBO observations and verify the label."""
    config = checkpoint["configuration"]
    maximum = config["maximum"]
    initial_count = checkpoint["initial_queries"]
    observations = checkpoint["observations"]
    if any(maximum) and len(observations) != initial_count + 16:
        raise ValueError("CC-GP requires initialization and exactly 16 CBO queries")
    history, verified = [], []
    for row in observations:
        raw = read_trial(row)
        value = travel(raw) if row["trajectory_complete"] else None
        safe = passes(row)
        current = dict(row, success=safe, observed_joint_travel_rad=value,
                       qualified_joint_travel_rad=value if safe else None)
        history.append(current)
        if safe and raw.get("counterfactual_cache_version") == COUNTERFACTUAL_CACHE_VERSION:
            verified.append(current)

    selection = dict(caps_deg=None)
    posterior = None
    if any(maximum) and any(row["trajectory_complete"] for row in history):
        options = {key:config[key] for key in ("fit_maxiter", "sobol_points", "restarts", "optimizer_maxiter")}
        args = (maximum, config["seed"], history[:initial_count])
        model = TravelPosteriorSearch(*args, **options)
        model.state.update(observations=history, diagnostics=checkpoint["diagnostics"])
        model = TravelPosteriorSearch(*args, state=model.state, **options)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed(config["seed"], "botorch_fit", len(history)))
            model._fit()
        seed = stable_seed(config["seed"], "ccgp_slack_pull_train_v1")
        posterior = ProjectedPosterior(model, seed)
        selection = select(posterior, [row for row in history if row["success"]],
                           stable_seed(seed, "restart_screen"))
        selection["sobol_seed"] = seed
    result = verify_and_pull(maximum, selection, verified, replay,
                             lambda points: scores(posterior, posterior.unit(points))[1])
    return dict(result, selection=selection, maximum_caps_deg=maximum)


def verify_and_pull(maximum, selection, verified_history, replay, score_history):
    """Use the supplied shared-backend replay callback at most once per stage."""
    zero = [0.] * 12
    original = selection.get("caps_deg")
    if original is None:
        baseline = next((row for row in verified_history if caps(row) == zero), None)
        status = "no_open_axes" if not any(maximum) else "zero_no_95"
        if baseline is None:
            status += "_unverified"
        return dict(status=status,
                    caps_deg=zero, accepted=baseline, stage2=None, stage3=None, axes=[])

    measured, raw = replay(original, "stage2")
    if not passes(measured):
        fallback = None
        if verified_history:
            reliability = np.asarray(score_history([caps(row) for row in verified_history]))
            good = np.flatnonzero(reliability >= TARGET)
            index = (min(good, key=lambda i: (verified_history[i]["qualified_joint_travel_rad"], i))
                     if len(good) else int(np.argmax(reliability)))
            fallback = verified_history[index]
        return dict(status="historical_fallback" if fallback is not None else "no_verified_fallback",
                    caps_deg=caps(fallback) if fallback is not None else None,
                    accepted=fallback, stage2=measured, stage3=None, axes=[])

    release = maximum_release(raw)
    point, upper = np.asarray(original), np.asarray(maximum)
    axes = np.flatnonzero((upper > point) & (point - np.asarray(release, dtype=float) > RELEASE_MARGIN_DEG))
    result = dict(status="no_slack_axes", caps_deg=list(original), accepted=measured,
                  stage2=measured, stage3=None, axes=axes.tolist(), release_deg=release)
    if not len(axes):
        return result

    pulled = point.copy()
    pulled[axes] = upper[axes]
    trial, raw_trial = replay(pulled.tolist(), "stage3")
    result.update(stage3=trial, status="pull_failed_safety")
    if not passes(trial):
        return result
    clearance_drop = measured["minimum_clearance_m"]-trial["minimum_clearance_m"]
    old_travel, new_travel = travel(raw), travel(raw_trial)
    result.update(clearance_drop_m=clearance_drop, travel_delta_rad=new_travel-old_travel,
                  status="pull_failed_regression")
    if clearance_drop <= CLEARANCE_DROP_M and new_travel <= (1+RELATIVE_TRAVEL)*old_travel:
        result.update(status="adopted", accepted=trial, caps_deg=pulled.tolist())
    return result

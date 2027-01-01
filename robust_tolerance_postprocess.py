"""Chance-constrained selection and verification for completed CBO histories."""
from copy import deepcopy
import math

from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from botorch.optim.fit import fit_gpytorch_mll_scipy
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.mlls import VariationalELBO
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_ndtr as normal_log_cdf
from torch.quasirandom import SobolEngine
from torch.special import log_ndtr

from benchmark_paper_cbo import stable_seed
from literature_botorch_search import LiteratureJointSearch
from tasktol.counterfactual.runner import COUNTERFACTUAL_CACHE_VERSION

from sparse_tolerance_selection import (
    CLEARANCE, CLEARANCE_DROP_MM, RELATIVE_TRAVEL, TARGET, ZERO,
    Center, SparseSelection, caps, passes, project,
)

METHOD = "ccgp5_frozen_sparse_v1"
SUBSPACE_MAX_STARTS = 3
RADIUS = 5.
RAY_FACTORS = (.75, .85, .92)


def requires_clearance(checkpoint):
    """Only explicit record-only CBO histories (whiteboard) disable clearance."""
    return checkpoint["configuration"].get("constraint_metric", "minimum_clearance_m") is not None


class TravelPosteriorSearch(LiteratureJointSearch):
    objective_fields = ("observed_joint_travel_rad", "qualified_joint_travel_rad")


class ProjectedPosterior:
    def __init__(self, search, seed):
        self.search = search
        self.norm = search.state["normalization"]
        self.active = search.active
        self.maximum = torch.as_tensor(search.maximum[self.active], dtype=torch.double)
        draws = SobolEngine(len(self.active), scramble=True, seed=seed).draw(256, dtype=torch.double)
        self.offsets = RADIUS * (2*draws - 1)
        self.clearance_cutoff = (1000*search.clearance_m-self.norm["clearance_offset_mm"])/self.norm["clearance_scale_mm"]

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
        solver = self.search.models["solver"].posterior(inputs)
        z_solver = solver.mean.flatten()/(1+solver.variance.flatten().clamp_min(0.)).sqrt()
        failure = log_ndtr(-z_solver)
        if self.search.models["clearance"] is not None:
            clearance = self.search.models["clearance"].posterior(inputs)
            z_clearance = ((clearance.mean.flatten()-self.clearance_cutoff)
                           / clearance.variance.flatten().clamp_min(1e-18).sqrt())
            failure = torch.logaddexp(failure, log_ndtr(z_solver)+log_ndtr(-z_clearance))
        return failure.reshape(len(points), -1).logsumexp(-1) - math.log(len(self.offsets))

    def score(self, point):
        return float(scores(self, self.unit([point]))[1][0])

    def condition(self, center):
        """Mutating diagnostic for posterior comparisons only. Labeling never calls this."""
        models = self.search.models
        x = self.unit([center.point])

        def fixed(module):
            return deepcopy(module).requires_grad_(False)

        if center.row["solver_pass"]:
            for name, value, prefix in (("objective", center.travel, "velocity"),
                                        ("clearance", center.clearance_mm, "clearance")):
                gp = models[name]
                if name == "clearance" and gp is None:
                    continue
                suffix = "_mm" if name == "clearance" else ""
                y = ((value - self.norm[f"{prefix}_offset{suffix}"])
                     / self.norm[f"{prefix}_scale{suffix}"])
                inputs = torch.cat([gp.train_inputs[0], x])
                targets = torch.cat([gp.train_targets.flatten(), x.new_tensor([y])])[:, None]
                models[name] = SingleTaskGP(
                    inputs, targets, train_Yvar=torch.full_like(targets, 1e-6),
                    covar_module=fixed(gp.covar_module), mean_module=fixed(gp.mean_module),
                    outcome_transform=None).double().eval()

        # All outcomes (including incomplete paths) inform the probit model.
        # Its inducing locations are fixed observations. Only q(u) is learned.
        gp = models["solver"].model
        inputs = torch.cat([gp.train_inputs[0], x])
        targets = torch.cat([gp.train_targets.flatten(), x.new_tensor([float(center.row["solver_pass"])])])[:, None]
        cfg = self.search.configuration
        seed = stable_seed(cfg["seed"], "step3_B_variational_update", len(targets))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            updated = SingleTaskVariationalGP(
                inputs, targets, likelihood=BernoulliLikelihood(),
                mean_module=fixed(gp.mean_module), covar_module=fixed(gp.covar_module),
                inducing_points=inputs.clone(), learn_inducing_points=False).double()
            elbo = VariationalELBO(updated.likelihood, updated.model, num_data=len(inputs))
            if any(p.requires_grad and "variational_distribution" not in name
                   for name, p in elbo.named_parameters()):
                raise RuntimeError("Unexpected trainable GP hyperparameter")
            fit = fit_gpytorch_mll_scipy(elbo, options={"maxiter": cfg["fit_maxiter"], "ftol": 1.e-9})
            if fit.status.name not in ("SUCCESS", "STOPPED") or not math.isfinite(fit.fval):
                raise RuntimeError(f"Failed to condition feasibility GP: {fit}")
            models["solver"] = updated.eval()
        return dict(seed=seed, iterations=int(fit.step), status=fit.status.name, loss=float(fit.fval),
                    classifier_samples=len(inputs), regression_samples=len(models["objective"].train_targets))

    @torch.no_grad()
    def order_scores(self, points, clearance_floor_mm, travel_limit):
        """Log probability of meeting the center targets, for ordering only."""
        x = self.unit(points)
        mu, sigma = self.travel(x)
        v = self.search.models["solver"].posterior(x[:, None])
        z = v.mean.flatten() / torch.sqrt(1 + v.variance.flatten().clamp_min(0))
        log_q = normal_log_cdf(z.numpy())
        if clearance_floor_mm is not None:
            c = self.search.models["clearance"].posterior(x[:, None])
            mm = c.mean.flatten() * self.norm["clearance_scale_mm"] + self.norm["clearance_offset_mm"]
            sc = c.variance.flatten().clamp_min(1e-18).sqrt() * self.norm["clearance_scale_mm"]
            log_q += normal_log_cdf(((mm-clearance_floor_mm)/sc).numpy())
        log_q += normal_log_cdf(((travel_limit-mu)/sigma).numpy())
        if not np.isfinite(log_q).all():
            raise ValueError("Invalid center ordering probabilities")
        return list(zip(log_q.tolist(), mu.tolist()))

    def propose(self, free, reference, upper, history, visited, score, log):
        """Optimize only the free centers, retaining joint noise on every active axis."""
        sub = RestrictedPosterior(self, free)
        maximum = np.asarray(upper)[list(free)]

        def normalize(x):
            return tuple((np.asarray(x)[list(free)] / maximum).tolist())

        def expand(x):
            point = list(upper)
            for axis, value in zip(free, np.asarray(x)*maximum):
                point[axis] = float(value)
            return tuple(point)

        start = normalize(reference)
        pool = sorted({start, (0.,)*len(free), (1.,)*len(free)} | {normalize(x) for x in history})
        mu, safe = scores(sub, pool, batch_size=3)
        order = sorted(range(len(pool)), key=lambda i: (
            safe[i] < TARGET, mu[i] if safe[i] >= TARGET else -safe[i], pool[i]))
        starts = []
        for i in order:
            if all(np.max(np.abs(np.subtract(pool[i], x))) > .05 for x in starts):
                starts.append(pool[i])
            # Reserve the last slot for the projected reference, unless already chosen.
            if len(starts) == SUBSPACE_MAX_STARTS - 1:
                break
        if start not in starts:
            starts.append(start)
        routes = []
        for z in starts:
            route, _, _ = refine(sub, np.asarray(z), "SLSQP")
            routes.append(route)
            if route["status"] != 0 or route["endpoint_reliability"] < TARGET:
                routes.append(refine(sub, np.asarray(z), "COBYLA")[0])
        points = {expand(p) for p in sub.candidates.union(pool)}
        points.update(project(x, upper, free) for x in history | {reference})
        points = sorted(points.difference(visited))
        log.update(starts=starts, routes=routes, candidate_count=len(points))
        if not points:
            return None
        mu, safe = scores(self, self.unit(points), batch_size=3)
        log["peak"] = float(max(safe))
        for i in sorted(range(len(points)), key=lambda i: (mu[i], -safe[i], points[i])):
            # The batch prefilter tolerates roundoff. The singleton test is strict.
            if safe[i] >= TARGET-1e-12 and score(points[i]) >= TARGET:
                log["predicted_travel_rad"] = float(mu[i])
                return points[i]
        return None


class RestrictedPosterior:
    """Lift a normalized subspace to the existing joint GP without losing gradients."""

    def __init__(self, model, free):
        self.model = model
        self.indices = torch.tensor([list(model.active).index(i) for i in free], dtype=torch.long)
        self.norm = model.norm
        self.candidates = set()

    def lift(self, z):
        return z.new_ones((len(z), len(self.model.active))).index_copy(1, self.indices, z)

    def travel(self, z):
        if len(z) == 1:
            self.candidates.add(tuple(z.detach()[0].tolist()))
        return self.model.travel(self.lift(z))

    def log_failure(self, z):
        return self.model.log_failure(self.lift(z))


def scores(posterior, points, *, batch_size=24):
    with torch.no_grad():
        points = torch.as_tensor(points, dtype=torch.double)
        means = posterior.travel(points)[0].numpy()
        failure = torch.cat([posterior.log_failure(part) for part in points.split(batch_size)]).numpy()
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


def fit_posterior(checkpoint, history, *, clearance_minimum_m=CLEARANCE):
    config = checkpoint["configuration"]
    options = {key: config[key] for key in ("fit_maxiter", "sobol_points", "restarts", "optimizer_maxiter")}
    if not requires_clearance(checkpoint):
        options["constraint_metric"] = None
    else:
        options["clearance_m"] = clearance_minimum_m
    args = (config["maximum"], config["seed"], history[:checkpoint["initial_queries"]])
    model = TravelPosteriorSearch(*args, **options)
    model.state.update(observations=history, diagnostics=checkpoint["diagnostics"])
    model = TravelPosteriorSearch(*args, state=model.state, **options)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stable_seed(config["seed"], "botorch_fit", len(history)))
        model._fit()
    # Keep the seed namespace of the published CC-GP reference.
    seed = stable_seed(config["seed"], "ccgp_slack_pull_train_v1")
    return ProjectedPosterior(model, seed), seed


def postprocess(checkpoint, read_trial, replay, *, clearance_minimum_m=CLEARANCE):
    """Fit once on CBO history and use the same posterior for reference and sparse selection."""
    maximum = checkpoint["configuration"]["maximum"]
    observations = checkpoint["observations"]
    require_clearance = requires_clearance(checkpoint)
    if require_clearance and not math.isfinite(clearance_minimum_m):
        raise ValueError("Expected a finite minimum clearance")

    def valid(row):
        return passes(row, require_clearance=require_clearance, clearance_minimum_m=clearance_minimum_m)

    if any(maximum) and len(observations) != checkpoint["initial_queries"] + 16:
        raise ValueError("CC-GP requires initialization and exactly 16 CBO queries")
    history, cache, replays = [], {}, []
    for row in observations:
        raw = read_trial(row)
        value = travel(raw) if row["trajectory_complete"] else None
        center = Center(row, value)
        qualified = valid(row)
        history.append(dict(row, success=qualified, observed_joint_travel_rad=value,
                            qualified_joint_travel_rad=value if qualified else None))
        if raw.get("counterfactual_cache_version") == COUNTERFACTUAL_CACHE_VERSION:
            cache[center.point] = center

    def measure(point, stage):
        if len(point) != 12 or not all(0 <= x <= u for x, u in zip(point, maximum, strict=True)):
            raise ValueError("Center outside semantic bounds")
        if point not in cache:
            row, raw = replay(list(point), stage)
            if raw.get("counterfactual_cache_version") != COUNTERFACTUAL_CACHE_VERSION:
                raise ValueError("Center replay uses an obsolete backend")
            center = Center(row, travel(raw) if row["solver_pass"] else None)
            if point != center.point:
                raise ValueError("Wrong replay coordinates")
            cache[point] = center
            replays.append(dict(stage=stage, point=point))
        return cache[point]

    selection = dict(caps_deg=None)
    reference = None
    feasible = [r for r in history if r["success"]]
    if not any(maximum):
        status = "no_open_axes"
    elif not feasible:
        status = "no_feasible_history"
    else:
        posterior, seed = fit_posterior(checkpoint, history, clearance_minimum_m=clearance_minimum_m)
        selection = select(posterior, feasible, stable_seed(seed, "restart_screen"))
        selection["sobol_seed"] = seed
        status = "zero_no_95"
        if selection["caps_deg"] is not None:
            point = tuple(selection["caps_deg"])
            if posterior.score(point) >= TARGET:
                reference = measure(point, "stage2")
                status = "reference_failed"

    if reference and valid(reference.row):
        result = SparseSelection(posterior, maximum, history, reference, measure,
                                 require_clearance=require_clearance,
                                 clearance_minimum_m=clearance_minimum_m).run()
    else:
        # This is an entry fallback, not a GP-qualified sparse solution.
        baseline = measure(ZERO, "strict")
        ok = valid(baseline.row)
        result = dict(status=status if ok else status+"_unverified",
                      accepted=baseline.row if ok else None, caps_deg=list(ZERO) if ok else None,
                      stage3=None, reliability=None, axes=None)

    if not require_clearance:
        result["clearance_policy"] = "record_only"
    elif clearance_minimum_m != CLEARANCE:
        result["clearance_minimum_m"] = clearance_minimum_m
    return dict(result, method=METHOD, stage2=reference.row if reference else None,
                selection=selection, maximum_caps_deg=maximum, replays=replays)

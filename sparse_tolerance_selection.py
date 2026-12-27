"""Select a sparse label from verified centers with a fixed travel goal.

The support search only proposes which coordinates may be below their upper
bounds. The posterior always models the full joint APP / EXEC vector.
"""
from dataclasses import dataclass
import math

TARGET = .95
CLEARANCE = .005  # metres
CLEARANCE_DROP_MM = .1
RELATIVE_TRAVEL = .001
ZERO = (0.,) * 12


def caps(row):
    return list(row["actual_pre_caps_deg"] + row["actual_post_caps_deg"])


def passes(row):
    c = row["minimum_clearance_m"]
    return bool(row["solver_pass"] and c is not None and c >= CLEARANCE)


def support(point, upper):
    return tuple(i for i, (x, u) in enumerate(zip(point, upper, strict=True)) if x < u)


def project(point, upper, free):
    return tuple(x if i in free else upper[i] for i, x in enumerate(point))


@dataclass(frozen=True)
class Center:
    row: dict
    travel: float | None

    def __post_init__(self):
        if self.row["trajectory_complete"] != self.row["solver_pass"]:
            raise ValueError("Contradictory kinematic feedback")
        if self.row["solver_pass"]:
            if (self.travel is None or not math.isfinite(self.travel) or self.travel < 0.
                    or self.clearance_mm is None or not math.isfinite(self.clearance_mm)):
                raise ValueError("Complete center requires finite travel and clearance")
        elif self.travel is not None:
            raise ValueError("Incomplete center cannot supply travel")

    @property
    def point(self):
        return tuple(caps(self.row))

    @property
    def clearance_mm(self):
        c = self.row["minimum_clearance_m"]
        return None if c is None else 1000 * c


class SparseSelection:
    """Forward support growth and reverse deletion using the same verification rule."""

    def __init__(self, posterior, upper, history, reference, measure):
        self.gp = posterior
        self.upper = tuple(upper)
        self.reference = reference
        self.measure = measure
        self.axes = support(reference.point, upper)
        self.limit = reference.travel + RELATIVE_TRAVEL * reference.travel
        self.floor = max(1000 * CLEARANCE, reference.clearance_mm - CLEARANCE_DROP_MM)
        self.seen = {tuple(caps(r)) for r in history}
        self.starts = {tuple(caps(r)) for r in history if passes(r)}
        self.centers = {}
        self.scores = {}
        self.version = 0
        self.attempted = set()
        self.trace = []
        self.visits = []
        self.order = []

    def score(self, point):
        if point not in self.scores:
            value = self.gp.score(point)
            if not 0 <= value <= 1:
                raise ValueError("Invalid GP reliability")
            self.scores[point] = value
        return self.scores[point]

    def eligible(self, point):
        center = self.centers[point]
        return (passes(center.row) and center.clearance_mm >= self.floor
                and self.score(point) >= TARGET)

    def rank(self, point):
        travel = self.centers[point].travel
        return (max(0., travel - self.limit), len(support(point, self.upper)),
                travel, -self.score(point), point)

    def record(self, point, stage):
        if point in self.centers:
            return
        before = self.score(point)
        if stage in ("forward", "reverse") and before < TARGET:
            raise ValueError("Proposed center failed full-space reliability check")
        center = self.reference if stage == "reference" else self.measure(point, stage)
        if center.point != point:
            raise ValueError("Kinematic center differs from requested input")
        self.centers[point] = center
        if passes(center.row):
            self.starts.add(point)
        update = None
        if point not in self.seen:
            update = self.gp.condition(center)
            self.version += 1
            self.seen.add(point)
            self.scores.clear()
        # Old centers may lose or recover eligibility as the posterior changes.
        self.trace.append(dict(stage=stage, point=point, version=self.version, update=update,
                               before=before, after=self.score(point),
                               reference_score=self.score(self.reference.point),
                               in_budget=[p for p in self.centers if self.in_budget(p)]))

    def in_budget(self, point):
        return self.eligible(point) and self.centers[point].travel <= self.limit

    def best(self, free, *, strict=False):
        def allowed(point):
            axes = set(support(point, self.upper))
            return (axes < free if strict else axes <= free) and self.in_budget(point)
        return min(filter(allowed, self.centers), key=self.rank, default=None)

    def visit(self, free, stage):
        key = (tuple(sorted(free)), self.version)
        log = dict(stage=stage, free=key[0], version=self.version)
        self.visits.append(log)
        if not free:
            self.record(self.upper, "full")
        if self.best(free) is not None:
            log["decision"] = "reuse"
        elif not free or key in self.attempted:
            log["decision"] = "known_miss"
        else:
            self.attempted.add(key)
            proposed = self.gp.propose(key[0], self.reference.point, self.upper,
                                       self.starts, self.centers, self.score, log)
            if proposed is None:
                log["decision"] = "no_proposal"
            else:
                if not set(support(proposed, self.upper)) <= free:
                    raise ValueError("Proposal changed a fixed direction")
                self.record(proposed, stage)
                log.update(decision="check", point=proposed)
        log["picked"] = self.best(free)
        return log["picked"]

    def explore(self):
        free = set()
        choice = self.visit(free, "full")
        while choice is None and len(free) < len(self.axes):
            indices = [i for i in self.axes if i not in free]
            points = [project(self.reference.point, self.upper, free | {i}) for i in indices]
            scores = self.gp.order_scores(points, self.floor, self.limit)
            best = min(range(len(indices)), key=lambda i: (-scores[i][0], scores[i][1], indices[i]))
            axis = indices[best]
            self.order.append(axis)
            free.add(axis)
            choice = self.visit(free, "forward")
            self.visits[-1].update(axis=axis, indices=indices, log_probability_and_travel=scores)

        if choice is None:
            return
        free = set(support(choice, self.upper))
        while free:
            for axis in reversed(self.order):
                if axis not in free:
                    continue
                self.visit(free - {axis}, "reverse")
                # A new observation can also revive an older, smaller support.
                smaller = self.best(free, strict=True)
                if smaller is not None:
                    free = set(support(smaller, self.upper))
                    self.visits[-1]["reduced_to"] = sorted(free)
                    break
            else:
                break

    def run(self):
        self.record(self.reference.point, "reference")
        self.explore()
        # Keep the original goal during search. A lone slow candidate must
        # never be able to set its own stopping threshold.
        if not any(self.in_budget(p) for p in self.centers):
            self.record(ZERO, "strict")
        final = min(filter(self.eligible, self.centers), key=self.rank, default=None)
        winner = self.centers.get(final)
        status = "no_verified_label"
        if winner is not None:
            status = "selected" if self.in_budget(final) else "minimum_excess"
            if final == ZERO and self.reference.point != ZERO:
                status = "zero_fallback"
        return dict(
            status=status, accepted=winner.row if winner else None,
            caps_deg=list(final) if winner else None, reliability=self.score(final) if winner else None,
            axes=list(support(final, self.upper)) if winner else None,
            travel_delta_rad=winner.travel-self.reference.travel if winner else None,
            travel_excess_rad=self.rank(final)[0] if winner else None,
            clearance_drop_m=(self.reference.clearance_mm-winner.clearance_mm)/1000 if winner else None,
            stage3=dict(travel_limit_rad=self.limit, clearance_floor_mm=self.floor,
                        updates=self.version, order=self.order, visits=self.visits, trace=self.trace,
                        centers=[dict(row=v.row, travel_rad=v.travel, reliability=self.score(p),
                                      eligible=self.eligible(p)) for p, v in self.centers.items()]))

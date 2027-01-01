"""Select a sparse label under a frozen joint posterior and hard center budgets.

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


def passes(row, *, require_clearance=True, clearance_minimum_m=CLEARANCE):
    if not require_clearance:
        return bool(row["solver_pass"])
    c = row["minimum_clearance_m"]
    return bool(row["solver_pass"] and c is not None and c >= clearance_minimum_m)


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
    """Grow and prune the support while retaining the verified reference."""

    def __init__(self, posterior, upper, history, reference, measure, *, require_clearance=True,
                 clearance_minimum_m=CLEARANCE):
        self.gp = posterior
        self.upper = tuple(upper)
        self.reference = reference
        self.measure = measure
        self.axes = support(reference.point, upper)
        self.limit = reference.travel + RELATIVE_TRAVEL * reference.travel
        self.clearance_minimum_m = clearance_minimum_m
        self.floor = (max(1000 * clearance_minimum_m, reference.clearance_mm - CLEARANCE_DROP_MM)
                      if require_clearance else None)
        self.starts = {tuple(caps(r)) for r in history if self.valid(r)}
        self.centers = {}
        self.scores = {}
        self.attempted = set()
        self.trace = []
        self.visits = []
        self.order = []

    def valid(self, row):
        return passes(row, require_clearance=self.floor is not None,
                      clearance_minimum_m=self.clearance_minimum_m)

    def score(self, point):
        if point not in self.scores:
            value = self.gp.score(point)
            if not 0 <= value <= 1:
                raise ValueError("Invalid GP reliability")
            self.scores[point] = value
        return self.scores[point]

    def eligible(self, point):
        center = self.centers[point]
        return (center.row["solver_pass"] and (self.floor is None or center.clearance_mm >= self.floor)
                and center.travel <= self.limit and self.score(point) >= TARGET)

    def rank(self, point):
        travel = self.centers[point].travel
        return (len(support(point, self.upper)), travel, -self.score(point), point)

    def record(self, point, stage):
        if point in self.centers:
            return
        reliability = self.score(point)
        if stage in ("forward", "reverse") and reliability < TARGET:
            raise ValueError("Proposed center failed full-space reliability check")
        center = self.reference if stage == "reference" else self.measure(point, stage)
        if center.point != point:
            raise ValueError("Kinematic center differs from requested input")
        self.centers[point] = center
        # Feasible observations can seed later solves. They never condition
        # the CBO posterior or invalidate its cached scores.
        if self.valid(center.row):
            self.starts.add(point)
        self.trace.append(dict(stage=stage, point=point, reliability=reliability,
                               eligible=self.eligible(point)))

    def best(self, free):
        def allowed(point):
            return set(support(point, self.upper)) <= free and self.eligible(point)
        return min(filter(allowed, self.centers), key=self.rank, default=None)

    def visit(self, free, stage):
        key = tuple(sorted(free))
        log = dict(stage=stage, free=key)
        self.visits.append(log)
        if not free:
            self.record(self.upper, "full")
        if self.best(free) is not None:
            log["decision"] = "reuse"
        elif not free or key in self.attempted:
            log["decision"] = "known_miss"
        else:
            self.attempted.add(key)
            proposed = self.gp.propose(key, self.reference.point, self.upper,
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

        # With all reference directions free the reference itself is eligible.
        if choice is None:
            raise RuntimeError("Lost the verified reference under the frozen posterior")
        free = set(support(choice, self.upper))
        while free:
            for axis in reversed(self.order):
                if axis not in free:
                    continue
                smaller = self.visit(free - {axis}, "reverse")
                if smaller is not None:
                    free = set(support(smaller, self.upper))
                    self.visits[-1]["reduced_to"] = sorted(free)
                    break
            else:
                break

    def run(self):
        self.record(self.reference.point, "reference")
        if not self.eligible(self.reference.point):
            raise ValueError("Sparse selection requires a verified, reliable reference")
        self.explore()
        final = self.best(set(self.axes))
        winner = self.centers[final]
        return dict(
            status="selected", accepted=winner.row, caps_deg=list(final), reliability=self.score(final),
            axes=list(support(final, self.upper)), travel_delta_rad=winner.travel-self.reference.travel,
            travel_excess_rad=max(0., winner.travel-self.limit),
            clearance_drop_m=(self.reference.clearance_mm-winner.clearance_mm)/1000,
            stage3=dict(travel_limit_rad=self.limit, clearance_floor_mm=self.floor,
                        updates=0, order=self.order, visits=self.visits, trace=self.trace,
                        centers=[dict(row=v.row, travel_rad=v.travel, reliability=self.score(p),
                                      eligible=self.eligible(p)) for p, v in self.centers.items()]))

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .objective import RangedObjective
from .types import OptimizerSettings


@dataclass(frozen=True)
class SolverResult:
    q: np.ndarray
    cost: float
    iterations: int
    gradient_norm: float
    elapsed_ms: float
    converged: bool
    task_costs: dict[str, float]


class PANOCSolver:
    """Pure-Python port of OpEn 0.7.7's box-constrained PANOC core.

    The implementation follows ``PANOCEngine``: local-Lipschitz initialisation,
    gamma=0.95/L, projected forward-backward residual, FBE line search and a
    10-entry L-BFGS residual direction.  It is kept in Python deliberately so
    the project has no Rust runtime dependency.
    """

    _GAMMA_COEFF = 0.95
    _LIP_EPS = 1e-6
    _LIP_DELTA = 1e-12
    _LIP_UPDATE_EPS = 1e-6
    _MEMORY = 10
    _SY_EPSILON = 1e-10
    _CBFGS_EPSILON = 1e-8
    _CBFGS_ALPHA = 1.0
    _MAX_LIPSCHITZ_UPDATES = 10
    _MAX_LIPSCHITZ = 1e9
    _MAX_LINESEARCH_ITERATIONS = 10

    def __init__(self, settings: OptimizerSettings = OptimizerSettings()) -> None:
        self.settings = settings

    def _gradient(self, objective: RangedObjective, q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Forward numerical gradient used by the author's objective master.

        Bounds are intentionally *not* applied to the finite-difference probe.
        OpEn applies its rectangle only in the projected forward--backward step;
        clipping the probe changes the objective gradient at a joint limit.
        ``lower`` and ``upper`` remain arguments to keep the public private API
        stable for callers that supplied them before this faithful port.
        """
        base = float(objective.evaluate(q))
        gradient = np.zeros_like(q)
        h = self.settings.gradient_epsilon
        for index in range(q.size):
            perturbed = q.copy()
            perturbed[index] += h
            gradient[index] = (float(objective.evaluate(perturbed)) - base) / h
        return gradient

    def _solve_gradient(
        self,
        source_objective: RangedObjective,
        cached_objective: RangedObjective,
        q: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:
        """Use the hybrid derivative path without removing the reference FD."""
        if (
            self.settings.use_analytic_gradient
            and hasattr(source_objective, "gradient")
        ):
            return source_objective.gradient(
                q,
                self.settings.gradient_epsilon,
                lower,
                upper,
                self.settings.expensive_gradient_refresh_rad,
            )
        return self._gradient(cached_objective, q, lower, upper)

    @staticmethod
    def _lbfgs_apply(vector: np.ndarray, s_history: list[np.ndarray], y_history: list[np.ndarray], rho_history: list[float]) -> np.ndarray:
        """``lbfgs 0.2::Lbfgs::apply_hessian`` in NumPy form.

        The Rust buffer stores newest pairs at index zero, which is the reverse
        of the common append-only textbook pseudocode.
        """
        if not s_history:
            return vector.copy()
        q = vector.copy()
        alphas: list[float] = []
        for s, y, rho in zip(s_history, y_history, rho_history, strict=True):
            alpha = rho * float(np.dot(s, q))
            q -= alpha * y
            alphas.append(alpha)
        # The crate stores H0 = gamma I, with gamma from the newest pair.
        q *= float(np.dot(s_history[0], y_history[0])) / float(np.dot(y_history[0], y_history[0]))
        for s, y, rho, alpha in zip(reversed(s_history), reversed(y_history), reversed(rho_history), reversed(alphas), strict=True):
            q += s * (alpha - rho * float(np.dot(y, q)))
        return q

    def _lbfgs_update(
        self,
        residual: np.ndarray,
        state: np.ndarray,
        old_residual: np.ndarray | None,
        old_state: np.ndarray | None,
        s_history: list[np.ndarray],
        y_history: list[np.ndarray],
        rho_history: list[float],
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Port ``Lbfgs::update_hessian`` including the C-BFGS gate.

        A rejected pair deliberately does not update the old pair, matching the
        upstream crate.  That detail matters on non-convex ranged objectives.
        """
        if old_residual is None or old_state is None:
            return residual.copy(), state.copy(), True

        s = state - old_state
        y = residual - old_residual
        ys = float(np.dot(s, y))
        s_norm_sq = float(np.dot(s, s))
        if s_norm_sq <= np.finfo(float).tiny or ys <= self._SY_EPSILON:
            return old_residual, old_state, False
        cbfgs_lhs = ys / s_norm_sq
        cbfgs_rhs = self._CBFGS_EPSILON * float(np.linalg.norm(residual)) ** self._CBFGS_ALPHA
        if cbfgs_lhs <= cbfgs_rhs:
            return old_residual, old_state, False

        s_history.insert(0, s)
        y_history.insert(0, y)
        rho_history.insert(0, 1.0 / ys)
        if len(s_history) > self._MEMORY:
            s_history.pop()
            y_history.pop()
            rho_history.pop()
        return residual.copy(), state.copy(), True

    def _half_step(self, q: np.ndarray, gradient: np.ndarray, gamma: float, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gradient_step = q - gamma * gradient
        return gradient_step, np.clip(gradient_step, lower, upper)

    @staticmethod
    def _fbe(cost: float, gradient: np.ndarray, gradient_step: np.ndarray, half_step: np.ndarray, gamma: float) -> float:
        return cost - 0.5 * gamma * float(np.dot(gradient, gradient)) + 0.5 * float(np.dot(gradient_step - half_step, gradient_step - half_step)) / gamma

    def _update_lipschitz(
        self,
        objective: RangedObjective,
        q: np.ndarray,
        cost: float,
        gradient: np.ndarray,
        gamma: float,
        lip: float,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Faithful port of ``PANOCEngine::update_lipschitz_constant``."""
        gradient_step, half = self._half_step(q, gradient, gamma, lower, upper)
        residual = q - half
        half_cost = float(objective.evaluate(half))
        was_updated = False
        updates = 0
        while updates < self._MAX_LIPSCHITZ_UPDATES and lip < self._MAX_LIPSCHITZ:
            rhs = (
                cost
                + self._LIP_UPDATE_EPS * abs(cost)
                - float(np.dot(gradient, residual))
                + (self._GAMMA_COEFF / (2.0 * gamma)) * float(np.dot(residual, residual))
            )
            if half_cost <= rhs:
                break
            was_updated = True
            lip *= 2.0
            gamma *= 0.5
            gradient_step, half = self._half_step(q, gradient, gamma, lower, upper)
            half_cost = float(objective.evaluate(half))
            residual = q - half
            updates += 1
        return gamma, lip, gradient_step, half, residual, was_updated

    def solve(self, objective: RangedObjective, seed: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> SolverResult:
        # PANOC repeatedly requests f(q) immediately before a finite-difference
        # gradient at the same q.  Caching inside one solve removes duplicate
        # FK/loss work without changing any numerical value or evaluation order
        # of distinct points.
        source_objective = objective

        class CachedObjective:
            def __init__(self) -> None:
                self.values: dict[bytes, float] = {}

            def evaluate(self, q: np.ndarray, include_breakdown: bool = False):
                if include_breakdown:
                    return source_objective.evaluate(q, include_breakdown=True)
                key = np.ascontiguousarray(q).tobytes()
                cached = self.values.get(key)
                if cached is None:
                    cached = float(source_objective.evaluate(q))
                    self.values[key] = cached
                return cached

        objective = CachedObjective()  # type: ignore[assignment]
        started = time.perf_counter()
        q = np.clip(seed.copy(), lower, upper)
        # OpEn LipschitzEstimator: h_i=max(eps*q_i, delta), then ||dg||/||h||.
        # Its public implementation intentionally leaves ``u`` at u+h.
        g = self._solve_gradient(
            source_objective, objective, q, lower, upper,
        )
        h = np.maximum(self._LIP_EPS * q, self._LIP_DELTA)
        q_lip = q + h
        g_lip = self._solve_gradient(
            source_objective, objective, q_lip, lower, upper,
        )
        lip = float(np.linalg.norm(g_lip - g) / max(np.linalg.norm(h), 1e-10))
        q = q_lip
        gamma = self._GAMMA_COEFF / max(lip, 1e-10)
        s_history: list[np.ndarray] = []
        y_history: list[np.ndarray] = []
        rho_history: list[float] = []
        old_state: np.ndarray | None = None
        old_residual: np.ndarray | None = None
        converged = False
        iterations = 0

        for iterations in range(1, self.settings.max_iterations + 1):
            if time.perf_counter() - started >= self.settings.max_time_s:
                break
            cost = float(objective.evaluate(q))
            gradient_step, half = self._half_step(q, g, gamma, lower, upper)
            residual = q - half
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm < self.settings.gradient_tolerance:
                converged = True
                q = half
                break

            gamma, lip, gradient_step, half, residual, reset_history = self._update_lipschitz(
                objective, q, cost, g, gamma, lip, lower, upper
            )
            if reset_history:
                s_history.clear(); y_history.clear(); rho_history.clear()
                old_state = None; old_residual = None
            residual_norm = float(np.linalg.norm(residual))

            old_residual, old_state, _ = self._lbfgs_update(
                residual, q, old_residual, old_state, s_history, y_history, rho_history
            )

            # The first OpEn iteration is exactly the safe projected half-step.
            if iterations == 1:
                candidate = half
            else:
                direction = self._lbfgs_apply(residual, s_history, y_history, rho_history)
                fbe_rhs = self._fbe(cost, g, gradient_step, half, gamma) - ((1.0 - self._GAMMA_COEFF) / (4.0 * gamma)) * residual_norm * residual_norm
                tau = 1.0
                candidate = half.copy()
                accepted = False
                for _ in range(self._MAX_LINESEARCH_ITERATIONS + 1):
                    trial = q - (1.0 - tau) * residual - tau * direction
                    # ``PANOCEngine`` keeps this last u_plus even when all
                    # ten line-search reductions reject it (an upstream edge
                    # case caused by its final unconditional u_plus copy).
                    candidate = trial
                    trial_cost = float(objective.evaluate(trial))
                    trial_g = self._solve_gradient(
                        source_objective, objective, trial, lower, upper,
                    )
                    trial_step, trial_half = self._half_step(trial, trial_g, gamma, lower, upper)
                    if self._fbe(trial_cost, trial_g, trial_step, trial_half, gamma) <= fbe_rhs:
                        candidate = trial
                        accepted = True
                        break
                    tau *= 0.5
                if not accepted:
                    # Kept for readability: candidate already is the final
                    # cached u_plus, exactly as in OpEn 0.7.7.
                    pass

            q = candidate
            g = self._solve_gradient(
                source_objective, objective, q, lower, upper,
            )

        final_cost, parts = objective.evaluate(q, include_breakdown=True)
        final_step, final_half = self._half_step(q, g, gamma, lower, upper)
        residual_norm = float(np.linalg.norm(q - final_half))
        return SolverResult(final_half, float(final_cost), iterations, residual_norm, (time.perf_counter() - started) * 1000.0, converged, parts)

"""Matrix-free pseudo-arclength continuation with Newton-Krylov solves."""

from dataclasses import dataclass, field
import time

import numpy as np
import scipy.linalg
from scipy.sparse.linalg import (
    ArpackNoConvergence, LinearOperator, eigsh, gmres, lgmres,
)


class KrylovConvergenceError(RuntimeError):
    """Raised when both the Krylov solve and the optional fallback fail."""


@dataclass(frozen=True)
class KrylovOptions:
    """Configure the iterative linear solver used inside Newton's method."""

    method: str = "lgmres"
    relative_tolerance: float = 1e-7
    absolute_tolerance: float = 0.0
    maximum_iterations: int = 100
    restart: int = 40
    recycle_subspace: bool = True
    adaptive_tolerance: bool = True
    dense_fallback: bool = True

    def __post_init__(self):
        if self.method not in {"gmres", "lgmres"}:
            raise ValueError("method must be 'gmres' or 'lgmres'")
        if not 0 < self.relative_tolerance < 1:
            raise ValueError("relative_tolerance must lie between zero and one")
        if self.absolute_tolerance < 0:
            raise ValueError("absolute_tolerance cannot be negative")
        if self.maximum_iterations < 1 or self.restart < 1:
            raise ValueError("Krylov iteration limits must be positive")


@dataclass(frozen=True)
class Continuation3Options:
    """Numerical controls for matrix-free pseudo-arclength continuation."""

    maximum_steps: int = 1000
    initial_step: float = 1e-3
    minimum_step: float = 1e-6
    maximum_step: float = 2e-2
    maximum_newton_iterations: int = 8
    target_newton_iterations: int = 4
    residual_tolerance: float = 1e-8
    correction_tolerance: float = 1e-8
    stability_check_interval: int = 1
    eigenvalue_tolerance: float = 1e-6
    eigenvalue_maximum_iterations: int = 300
    plot_real_time: bool = False
    verbose: bool = True
    krylov: KrylovOptions = field(default_factory=KrylovOptions)

    def __post_init__(self):
        if self.maximum_steps < 1 or self.maximum_newton_iterations < 1:
            raise ValueError("iteration limits must be positive")
        if not 0 < self.minimum_step <= self.initial_step <= self.maximum_step:
            raise ValueError(
                "step sizes must satisfy minimum_step <= initial_step <= maximum_step"
            )
        if self.target_newton_iterations < 1:
            raise ValueError("target_newton_iterations must be positive")
        if self.residual_tolerance <= 0 or self.correction_tolerance <= 0:
            raise ValueError("Newton tolerances must be positive")
        if self.stability_check_interval < 1:
            raise ValueError("stability_check_interval must be at least one")


@dataclass
class ContinuationStatistics:
    """Counters that make performance and convergence visible to the user."""

    accepted_steps: int = 0
    rejected_steps: int = 0
    newton_iterations: int = 0
    residual_evaluations: int = 0
    jacobian_vector_products: int = 0
    krylov_solves: int = 0
    krylov_iterations: int = 0
    dense_fallbacks: int = 0
    stability_evaluations: int = 0


class Continuation3:
    """Trace an equilibrium path without materializing tangent matrices.

    Required model callbacks
    ------------------------
    ``residual(state, model)``
        Return the ``n`` equilibrium equations for an ``n + 1`` state.
    ``jvp(state, direction, model)``
        Return the Jacobian-vector product with respect to the complete state.

    Optional model entries
    ----------------------
    ``preconditioner(state, reference_tangent, model)``
        Return a ``LinearOperator`` approximating the inverse augmented
        Jacobian. It is passed to GMRES/LGMRES as a left preconditioner.
    ``jacobian(state, model)``
        Dense Jacobian used only as a fallback after Krylov failure.
    ``structural_jvp(state, displacement_direction, model)``
        Product with the symmetric structural tangent. It enables matrix-free
        stability checks through the smallest algebraic eigenvalue.
    ``output_function``, ``plotter``, ``boundary``
        Follow the same conventions as :class:`Continuation2`.
    """

    def __init__(self, model, options=None):
        if "residual" not in model or "jvp" not in model:
            raise ValueError("Continuation3 requires model['residual'] and model['jvp']")
        self.model = model
        if options is None:
            options = Continuation3Options()
        elif isinstance(options, dict):
            options = Continuation3Options(**options)
        elif not isinstance(options, Continuation3Options):
            raise TypeError("options must be Continuation3Options, a dictionary, or None")
        self.options = options
        self.statistics = ContinuationStatistics()
        self.branches = {}
        self.plotter = model.get("plotter")
        self._recycled_vectors = []
        self._last_gui_event_time = -np.inf

    def _process_gui_events(self, *, force=False):
        """Service an interactive plot between nonlinear solver operations."""
        if not self.options.plot_real_time or self.plotter is None:
            return
        now = time.monotonic()
        interval = max(float(self.model.get("gui_event_interval", 0.1)), 0.0)
        if not force and now - self._last_gui_event_time < interval:
            return
        self._last_gui_event_time = now
        process_events = getattr(self.plotter, "process_events", None)
        if process_events is not None:
            process_events()

    def residual(self, state):
        self.statistics.residual_evaluations += 1
        return np.asarray(self.model["residual"](state, self.model), dtype=float)

    def jvp(self, state, direction):
        self.statistics.jacobian_vector_products += 1
        return np.asarray(
            self.model["jvp"](state, direction, self.model), dtype=float
        )

    def augmented_operator(self, state, reference_tangent):
        """Build the matrix-free Jacobian of the augmented Newton equations."""
        size = np.asarray(state).size

        def product(direction):
            equilibrium_product = self.jvp(state, direction)
            arc_length_product = np.dot(reference_tangent, direction)
            return np.append(equilibrium_product, arc_length_product)

        return LinearOperator((size, size), matvec=product, dtype=float)

    def tangent_vector(self, state, reference_tangent):
        """Compute and orient a tangent through a matrix-free bordered solve."""
        right_hand_side = np.zeros(np.asarray(state).size)
        right_hand_side[-1] = 1.0
        tangent = self._linear_solve(
            self.augmented_operator(state, reference_tangent),
            right_hand_side, state, reference_tangent,
        )
        norm = np.linalg.norm(tangent)
        if not np.isfinite(norm) or norm == 0:
            raise KrylovConvergenceError("the computed tangent has zero or invalid norm")
        tangent /= norm
        if np.dot(tangent, reference_tangent) < 0:
            tangent = -tangent
        return tangent

    def continue_branch(self, initial_state, initial_tangent, direction=1.0,
                        branch_name="default"):
        """Trace one branch and return its list of accepted point records."""
        state = np.asarray(initial_state, dtype=float).copy()
        tangent = np.asarray(initial_tangent, dtype=float).copy()
        tangent_norm = np.linalg.norm(tangent)
        if not np.isfinite(tangent_norm) or tangent_norm == 0:
            raise ValueError("initial_tangent must have a finite, nonzero norm")
        if tangent.shape != state.shape:
            raise ValueError("initial_state and initial_tangent must have the same shape")
        tangent /= tangent_norm
        self._recycled_vectors.clear()
        step = self.options.initial_step
        residual_scale = float(self.model.get("residual_scale", 1.0))
        residual_scale = max(abs(residual_scale), np.finfo(float).eps)
        stability, point_type = self._stability(state)
        self.branches.setdefault(branch_name, [])
        branch_step = 0
        self._process_gui_events(force=True)

        while branch_step < self.options.maximum_steps:
            self._process_gui_events()
            if step < self.options.minimum_step:
                self._log("Step size is below the minimum; stopping continuation.")
                break

            trial = state + step * direction * tangent
            converged = False

            for iteration in range(1, self.options.maximum_newton_iterations + 1):
                self._process_gui_events()
                equilibrium_residual = self.residual(trial)
                arc_length_residual = (
                    np.dot(trial - state, tangent) - step * direction
                )
                augmented_residual = np.append(
                    equilibrium_residual, arc_length_residual
                )
                nonlinear_error = np.linalg.norm(
                    equilibrium_residual, np.inf
                ) / residual_scale

                try:
                    correction = self._linear_solve(
                        self.augmented_operator(trial, tangent),
                        -augmented_residual, trial, tangent,
                        nonlinear_error=nonlinear_error,
                    )
                except KrylovConvergenceError as error:
                    self._log(f"Krylov solve failed: {error}")
                    break

                trial += correction
                self._process_gui_events()
                correction_error = np.linalg.norm(correction, np.inf) / (
                    np.linalg.norm(trial, np.inf) + np.finfo(float).eps
                )
                self.statistics.newton_iterations += 1
                if (nonlinear_error <= self.options.residual_tolerance
                        and correction_error <= self.options.correction_tolerance):
                    converged = True
                    break

            if not converged:
                self.statistics.rejected_steps += 1
                step *= 0.5
                self._recycled_vectors.clear()
                self._log(f"Corrector failed; reducing step to {step:.3e}.")
                continue

            try:
                new_tangent = self.tangent_vector(trial, tangent)
            except KrylovConvergenceError as error:
                self.statistics.rejected_steps += 1
                step *= 0.5
                self._recycled_vectors.clear()
                self._log(f"Tangent solve failed: {error}; reducing step to {step:.3e}.")
                continue

            self.statistics.accepted_steps += 1
            branch_step += 1
            state = trial
            tangent = new_tangent
            point_type = "PR"

            if branch_step % self.options.stability_check_interval == 0:
                new_stability, new_type = self._stability(state)
                if np.isfinite(stability) and stability * new_stability < 0:
                    new_type = "BIF"
                stability, point_type = new_stability, new_type

            record = self._save_result(
                branch_name, state, tangent, stability, point_type
            )
            step = self._adjust_step(step, iteration)
            self._log(
                f"step={branch_step} newton={iteration} "
                f"residual={nonlinear_error:.3e} correction={correction_error:.3e} "
                f"arc_step={step:.3e}"
            )
            if self._outside_boundary(state):
                self._log("Solution boundary reached; stopping continuation.")
                break

        return self.branches[branch_name]

    def _linear_solve(self, operator, right_hand_side, state,
                      reference_tangent, nonlinear_error=None):
        self.statistics.krylov_solves += 1
        iterations = 0

        def count_iteration(_):
            nonlocal iterations
            iterations += 1
            self._process_gui_events()

        relative_tolerance = self.options.krylov.relative_tolerance
        if self.options.krylov.adaptive_tolerance and nonlinear_error is not None:
            # Early Newton iterations do not require an over-solved linear
            # system. The requested final Krylov tolerance remains the floor.
            relative_tolerance = min(
                0.25,
                max(relative_tolerance, 0.1 * np.sqrt(max(nonlinear_error, 0.0))),
            )

        preconditioner = None
        if self.model.get("preconditioner") is not None:
            preconditioner = self.model["preconditioner"](
                state, reference_tangent, self.model
            )

        if self.options.krylov.method == "lgmres":
            recycled = self._recycled_vectors if self.options.krylov.recycle_subspace else None
            solution, info = lgmres(
                operator, right_hand_side,
                rtol=relative_tolerance,
                atol=self.options.krylov.absolute_tolerance,
                maxiter=self.options.krylov.maximum_iterations,
                inner_m=self.options.krylov.restart,
                outer_v=recycled,
                store_outer_Av=False,
                M=preconditioner,
                callback=count_iteration,
            )
        else:
            solution, info = gmres(
                operator, right_hand_side,
                rtol=relative_tolerance,
                atol=self.options.krylov.absolute_tolerance,
                restart=self.options.krylov.restart,
                maxiter=self.options.krylov.maximum_iterations,
                M=preconditioner,
                callback=count_iteration,
                callback_type="pr_norm",
            )
        self.statistics.krylov_iterations += iterations
        if info == 0 and np.all(np.isfinite(solution)):
            return solution

        if self.options.krylov.dense_fallback and self.model.get("jacobian") is not None:
            self.statistics.dense_fallbacks += 1
            jacobian = np.asarray(self.model["jacobian"](state, self.model))
            bordered = np.vstack((jacobian, reference_tangent))
            try:
                return scipy.linalg.solve(bordered, right_hand_side)
            except scipy.linalg.LinAlgError:
                return scipy.linalg.lstsq(bordered, right_hand_side)[0]
        raise KrylovConvergenceError(f"{self.options.krylov.method} returned info={info}")

    def _stability(self, state):
        structural_jvp = self.model.get("structural_jvp")
        if structural_jvp is None:
            return np.nan, "PR"
        n = int(self.model.get("n", np.asarray(state).size - 1))

        def product(direction):
            return np.asarray(structural_jvp(state, direction, self.model), dtype=float)

        operator = LinearOperator((n, n), matvec=product, dtype=float)
        self.statistics.stability_evaluations += 1
        if n == 1:
            eigenvalue = float(product(np.ones(1))[0])
        else:
            try:
                eigenvalue = eigsh(
                    operator, k=1, which="SA", return_eigenvectors=False,
                    tol=self.options.eigenvalue_tolerance,
                    maxiter=self.options.eigenvalue_maximum_iterations,
                )[0]
            except ArpackNoConvergence:
                if self.model.get("jacobian") is None:
                    raise
                dense_jacobian = np.asarray(
                    self.model["jacobian"](state, self.model)
                )
                structural_tangent = dense_jacobian[:n, :n]
                eigenvalue = np.linalg.eigvalsh(
                    (structural_tangent + structural_tangent.T) * 0.5
                )[0]
        stability = -float(eigenvalue)
        return stability, "SN" if stability > 1e-8 else "PR"

    def _save_result(self, branch_name, state, tangent, stability, point_type):
        output = None
        labels = None
        if self.model.get("output_function") is not None:
            x, y, x_label, y_label = self.model["output_function"](state)
            output = (float(np.asarray(x)), float(np.asarray(y)))
            labels = (x_label, y_label)
        record = {
            "u": state.copy(),
            "t_u": tangent.copy(),
            "stability_check": stability,
            "point_type": point_type,
            "output": output,
            "labels": labels,
        }
        self.branches[branch_name].append(record)
        if self.options.plot_real_time and self.plotter is not None and output is not None:
            self.plotter.update(
                branch_name, *output, state=state, point_type=point_type,
                stability=stability,
                point_index=len(self.branches[branch_name]),
            )
        return record

    def _adjust_step(self, step, iterations):
        factor = np.clip(
            np.sqrt(self.options.target_newton_iterations / iterations), 0.5, 1.3
        )
        return float(np.clip(
            step * factor, self.options.minimum_step, self.options.maximum_step
        ))

    def _outside_boundary(self, state):
        if "boundary" not in self.model:
            return False
        boundary = np.asarray(self.model["boundary"])
        return bool(np.any(state < boundary[:, 0]) or np.any(state > boundary[:, 1]))

    def _log(self, message):
        if self.options.verbose:
            print(message)


__all__ = [
    "Continuation3", "Continuation3Options", "ContinuationStatistics",
    "KrylovOptions", "KrylovConvergenceError",
]

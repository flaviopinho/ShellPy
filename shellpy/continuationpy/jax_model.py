"""Adapters connecting JAX shell derivatives to matrix-free continuation."""

import numpy as np
import scipy.linalg
from scipy.sparse.linalg import LinearOperator


def build_jax_equilibrium_model(internal_force, tangent_product, external_force,
                                *, regularization=0.0, dense_tangent=None,
                                **model_entries):
    """Build the callback dictionary expected by :class:`Continuation3`.

    Parameters
    ----------
    internal_force:
        Callable returning the internal force for displacement coefficients.
    tangent_product:
        Callable ``tangent_product(coefficients, direction)`` produced by a
        ShellPy JAX factory with ``include_jvp=True``.
    external_force:
        Constant load vector. The equilibrium convention is
        ``internal_force + load_parameter * external_force = 0``.
    regularization:
        Optional diagonal Tikhonov term used by some manuscript examples.
    dense_tangent:
        Optional force-and-tangent callback used only for Krylov fallback.
    model_entries:
        Additional entries such as ``boundary``, ``plotter`` and
        ``output_function``.
    """
    external_force = np.asarray(external_force, dtype=float)
    n_dof = external_force.size

    def residual(state, model):
        coefficients = np.asarray(state[:-1])
        return (np.asarray(internal_force(coefficients))
                + external_force * state[-1]
                + regularization * coefficients)

    def structural_jvp(state, displacement_direction, model):
        coefficients = np.asarray(state[:-1])
        return (np.asarray(tangent_product(coefficients, displacement_direction))
                + regularization * displacement_direction)

    def jvp(state, direction, model):
        return (structural_jvp(state, direction[:-1], model)
                + external_force * direction[-1])

    model = {
        "n": n_dof,
        "residual": residual,
        "jvp": jvp,
        "structural_jvp": structural_jvp,
        **model_entries,
    }
    if dense_tangent is not None:
        def jacobian(state, model):
            _, tangent = dense_tangent(np.asarray(state[:-1]))
            tangent = np.asarray(tangent) + regularization * np.eye(n_dof)
            return np.column_stack((tangent, external_force))

        model["jacobian"] = jacobian
    return model


def factorized_structural_preconditioner(structural_tangent, *, parameter_scale=1.0):
    """Create a reusable block preconditioner from one structural tangent.

    Factoring an initial or occasionally refreshed tangent costs memory once,
    but can substantially reduce Krylov iterations. The continuation parameter
    uses the independent positive ``parameter_scale``.
    """
    structural_tangent = np.asarray(structural_tangent, dtype=float)
    if structural_tangent.ndim != 2 or structural_tangent.shape[0] != structural_tangent.shape[1]:
        raise ValueError("structural_tangent must be a square matrix")
    if parameter_scale <= 0:
        raise ValueError("parameter_scale must be positive")
    lu, pivots = scipy.linalg.lu_factor(structural_tangent)
    n = structural_tangent.shape[0]

    def factory(state, reference_tangent, model):
        def apply(vector):
            result = np.empty(n + 1)
            result[:-1] = scipy.linalg.lu_solve((lu, pivots), vector[:-1])
            result[-1] = vector[-1] / parameter_scale
            return result

        return LinearOperator((n + 1, n + 1), matvec=apply, dtype=float)

    return factory


__all__ = ["build_jax_equilibrium_model", "factorized_structural_preconditioner"]

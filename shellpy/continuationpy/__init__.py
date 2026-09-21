# shellpy/continuationpy/__init__.py

from .continuation import Continuation
from .continuation2 import Continuation2, ContinuationOptions
from .continuation3 import (
    Continuation3, Continuation3Options, ContinuationStatistics,
    KrylovConvergenceError, KrylovOptions,
)
from .jax_model import (
    build_jax_equilibrium_model, factorized_structural_preconditioner,
)

__all__ = [
    "Continuation", "Continuation2", "ContinuationOptions",
    "Continuation3", "Continuation3Options", "ContinuationStatistics",
    "KrylovOptions", "KrylovConvergenceError",
    "build_jax_equilibrium_model",
    "factorized_structural_preconditioner",
]

# Matrix-free continuation with `Continuation3`

`Continuation3` is intended for shell models where storing and factoring a
dense tangent matrix is the main memory or runtime limit. It applies a
pseudo-arclength Newton corrector and solves each augmented linear system with
GMRES or LGMRES. The solver asks the model only for products of the form
`Jacobian @ direction`.

## Minimal model

The state contains displacement coefficients followed by one load parameter.
Only two callbacks are required:

```python
model = {
    "n": number_of_displacement_dofs,
    "residual": lambda state, model: equilibrium_residual(state),
    "jvp": lambda state, direction, model: jacobian_vector_product(
        state, direction
    ),
}
```

Construct the solver with explicit, documented options:

```python
from shellpy.continuationpy import (
    Continuation3,
    Continuation3Options,
    KrylovOptions,
)

options = Continuation3Options(
    maximum_steps=1000,
    initial_step=1e-3,
    minimum_step=1e-6,
    maximum_step=2e-2,
    residual_tolerance=1e-8,
    correction_tolerance=1e-8,
    krylov=KrylovOptions(
        method="lgmres",
        relative_tolerance=1e-7,
        maximum_iterations=100,
        restart=40,
    ),
)
continuation = Continuation3(model, options)
branch = continuation.continue_branch(initial_state, initial_tangent)
print(continuation.statistics)
```

LGMRES is the default because it can recycle a small subspace between related
Newton systems. The stored matrix-vector pairs are recomputed because the
tangent changes with the state. The linear tolerance is relaxed during early
Newton iterations and approaches the requested value near convergence.

## JAX shell models

The FSDT6 and FSDT7-EAS factories accept `include_jvp=True`:

```python
internal_force, force_and_tangent, tangent_product = (
    fsdt6_strain_energy_internal_force_tangent_matrix_jax(
        shell, nx, ny, nz, include_jvp=True
    )
)
```

The returned `tangent_product(coefficients, direction)` uses `jax.jvp` and does
not materialize the Hessian. The adapter builds the complete equilibrium and
load-parameter products:

```python
from shellpy.continuationpy import build_jax_equilibrium_model

model = build_jax_equilibrium_model(
    internal_force,
    tangent_product,
    external_force,
    regularization=0.0,
    boundary=continuation_boundary,
    output_function=output,
    plotter=plotter,
    residual_scale=max(abs(external_force)),
)
```

Pass `dense_tangent=force_and_tangent` to the adapter to enable a dense fallback
if Krylov fails. This improves robustness but permits one expensive tangent
assembly after a failed iterative solve.

## Preconditioning

Large Ritz systems generally need a preconditioner. A user-provided callback
may return any SciPy `LinearOperator` that approximates the inverse augmented
Jacobian. ShellPy also provides a simple hybrid option that factors one dense
structural tangent and reuses it:

```python
from shellpy.continuationpy import factorized_structural_preconditioner

_, initial_tangent_matrix = force_and_tangent(initial_state[:-1])
model["preconditioner"] = factorized_structural_preconditioner(
    initial_tangent_matrix
)
```

This hybrid still stores one dense matrix, but avoids rebuilding and factoring
it during every Newton iteration. It is useful while a problem-specific sparse
or modal preconditioner is being developed.

## Stability and reliability

Provide `structural_jvp(state, direction, model)` to enable a matrix-free
smallest-eigenvalue calculation with `eigsh`. The reported stability indicator
uses the same sign convention as the existing shell stability function:
`stability = -smallest_eigenvalue`.

The implementation includes:

- step rejection and automatic step reduction after corrector failure;
- dense fallback when a dense Jacobian callback is available;
- separate nonlinear and Krylov tolerances;
- optional preconditioning and LGMRES subspace recycling;
- solution-boundary checks and reusable nonlinear plotting;
- counters for residuals, products, iterations, fallbacks and rejected steps.

`Continuation3` currently detects a stability sign change and labels the
accepted point as `BIF`. Exact critical-point location and branch switching are
still handled more completely by `Continuation2`. Complete article curves must
be compared before replacing a validated dense run with the matrix-free solver.

Run the small documented example with:

```bash
python -m examples.continuation.newton_krylov_cubic --plot
```

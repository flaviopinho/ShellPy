"""Advanced Newton-Krylov run of the Section 3.1 plate-strip benchmark.

The physical model is defined in
``asymmetric_cross_ply_plate_strip_fsdt6_jax.py``. This separate script keeps
the matrix-free Continuation3 configuration out of the introductory example.
Use the FSDT6 script first when learning or modifying the shell model.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import jax.numpy as jnp
import numpy as np
import scipy.linalg

try:
    # Used when the file is executed directly from this directory.
    from asymmetric_cross_ply_plate_strip_fsdt6_jax import (
        create_shell, output_results,
    )
except ImportError:
    # Used when the example is imported as a module from the repository root.
    from examples.composite_structures_submitted_paper.asymmetric_cross_ply_plate_strip_fsdt6_jax import (
        create_shell, output_results,
    )
from shellpy.continuationpy import (
    Continuation3,
    Continuation3Options,
    KrylovOptions,
    build_jax_equilibrium_model,
    factorized_structural_preconditioner,
)
from shellpy.fsdt6.load_energy import load_energy
from shellpy.fsdt6_jax import fsdt6_strain_energy_internal_force_tangent_matrix_jax
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.utils import ResultsWriter
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


REFERENCE_PATH = Path(__file__).with_name(
    "references"
) / (
    "asymmetric_cross_ply_plate_strip_kreja_schmidt_2006.txt"
)

# Reproducible performance-oriented configuration.  These values intentionally
# match the former command-line defaults and are kept beside the analysis.
MODES = 8
INTEGRATION = 8
MAX_STEPS = 8000
PLOT_EVERY = 1
DEFORMATION_SCALE = 1.0
NO_ANIMATION = False
KRYLOV_SOLVER = "lgmres"


if __name__ == "__main__":
    shell, thickness = create_shell(MODES)
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    external_force = tensor_derivative(load_energy(shell), 0)

    # Continuation3 uses JAX JVPs instead of assembling a dense tangent at
    # every Newton iteration. The dense callback remains available as a safe
    # fallback and to initialize the continuation direction.
    internal_force, force_and_tangent, tangent_product = (
        fsdt6_strain_energy_internal_force_tangent_matrix_jax(
            shell,
            INTEGRATION, INTEGRATION, INTEGRATION,
            include_jvp=True,
        )
    )
    _, initial_structural_tangent = force_and_tangent(jnp.zeros(n_dof))

    plotter = None
    if not NO_ANIMATION:
        plotter = NonlinearAnalysisPlotter(
            "Normalized central deflection (v/h)",
            "Pressure load [lb/in²]",
            reference=ReferenceCurve.from_file(
                REFERENCE_PATH, label="Kreja and Schmidt (2006)"
            ),
            shell=shell,
            grid_shape=(45, 9),
            displacement_scale=DEFORMATION_SCALE,
            update_interval=PLOT_EVERY,
        )

    continuation_boundary = np.empty((n_dof + 1, 2))
    continuation_boundary[:-1] = (-1.0e5, 1.0e5)
    continuation_boundary[-1] = (-1.0, 7.0)
    results = ResultsWriter.from_script(
        __file__, tags=(f"m{MODES}", f"q{INTEGRATION}")
    )
    if results.path.exists():
        results.path.unlink()
    saved_output = results.wrap_output(
        lambda state, *unused: output_results(shell, thickness, state)
    )
    print(f"Saving accepted continuation points to {results.path}")

    model = build_jax_equilibrium_model(
        internal_force,
        tangent_product,
        external_force,
        dense_tangent=force_and_tangent,
        boundary=continuation_boundary,
        output_function=saved_output,
        plotter=plotter,
    )
    try:
        model["preconditioner"] = factorized_structural_preconditioner(
            np.asarray(initial_structural_tangent)
        )
    except (np.linalg.LinAlgError, ValueError):
        # The iterative solver can continue without a preconditioner and can
        # still fall back to the dense tangent if necessary.
        pass

    continuation = Continuation3(
        model,
        Continuation3Options(
            maximum_steps=MAX_STEPS,
            initial_step=0.1,
            minimum_step=1.0e-6,
            maximum_step=10.0,
            maximum_newton_iterations=15,
            target_newton_iterations=5,
            residual_tolerance=1.0e-7,
            correction_tolerance=1.0e-7,
            plot_real_time=not NO_ANIMATION,
            krylov=KrylovOptions(
                method=KRYLOV_SOLVER,
                relative_tolerance=1.0e-7,
                maximum_iterations=100,
                dense_fallback=True,
            ),
        ),
    )

    initial_state = np.zeros(n_dof + 1)
    initial_jacobian = np.column_stack((
        np.asarray(initial_structural_tangent), external_force,
    ))
    _, _, right_vectors = scipy.linalg.svd(
        initial_jacobian, full_matrices=True
    )
    initial_tangent = right_vectors[-1]
    initial_tangent /= np.linalg.norm(initial_tangent)
    if initial_tangent[-1] < 0:
        initial_tangent = -initial_tangent

    continuation.continue_branch(
        initial_state, initial_tangent, 1.0, "Branch1"
    )

    curve_path = ResultsWriter.export_equilibrium_path(results.path)
    print(f"Exported equilibrium path to {curve_path}")

    if plotter is not None:
        plotter.show()

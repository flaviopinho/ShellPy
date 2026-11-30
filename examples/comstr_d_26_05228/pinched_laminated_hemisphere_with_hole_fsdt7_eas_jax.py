"""Pinched laminated hemisphere with an 18-degree hole using FSDT7-EAS.

Manuscript case: Section 3.4, seven-parameter FSDT7-EAS formulation.

Benchmark sources:
- Sze, Liu, and Lo (2004), DOI 10.1016/j.finel.2003.11.001.
- Laminated variant in Kreja and Schmidt (2006),
  DOI 10.1016/j.ijnonlinmec.2005.06.009.

Symmetry reduces the complete hemisphere to one quarter. The default model
retains 12 trial functions in both directions for all six kinematic fields,
giving 864 displacement degrees of freedom. In ShellPy, ``integration=12``
denotes 12 integration subintervals, each evaluated with four Gauss points.
The live equilibrium diagram compares the computed branch with the published
LRT56 curve and with complete-geometry Abaqus S4R and C3D20 results.
"""

import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import jax.numpy as jnp
import numpy as np
import sympy as sym

from shellpy import (ConstantThickness, MidSurfaceGeometry,
                     RectangularMidSurfaceDomain, Shell, xi1_, xi2_)
from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy.fsdt6.load_energy import load_energy
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.fsdt7_eas_jax import fsdt7_strain_energy_internal_force_tangent_matrix_jax
from shellpy.materials.laminate_orthotropic_material import Lamina, LaminateOrthotropicMaterial
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.utils import ResultsWriter, shell_stability_symmetric
from shellpy.visualization import NonlinearAnalysisPlotter

try:
    from .postprocessing.pinched_hemisphere_reference_curves import (
        load_pinched_hemisphere_reference_curves,
    )
except ImportError:  # Direct execution from this directory.
    from postprocessing.pinched_hemisphere_reference_curves import (
        load_pinched_hemisphere_reference_curves,
    )

PHI_EQUATOR = np.pi / 2
THETA_INWARD = 0.0
THETA_OUTWARD = np.pi / 2
SYMMETRY_LOAD_FRACTION = 0.5

# Numerical configuration used for the published run.  Edit these constants
# when preparing a new study; keeping them here makes the discretization and
# continuation settings visible and reproducible without command-line flags.
MODES = 12
INTEGRATION = 12
MAX_STEPS = 8000
MAXIMUM_LOAD = 1000.0
INITIAL_STEP = 0.5
MAXIMUM_STEP = 5.0
MINIMUM_STEP = 1.0e-6
TARGET_NEWTON_ITERATIONS = 5
RESIDUAL_TOLERANCE = 1.0e-7
INCREMENT_TOLERANCE = 1.0e-7
REGULARIZATION = 1.0e-4
NO_ANIMATION = False
PLOT_UPDATE_INTERVAL = 1
DEFORMATION_SCALE = 1.0
TANGENT_METHOD = "bordered"
JACOBIAN_UPDATE_INTERVAL = 1
STABILITY_CHECK_INTERVAL = 1

BOUNDARY_CONDITIONS = {
    "u1": {"xi1": ("S", "F"), "xi2": ("F", "F")},
    "u2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
    "u3": {"xi1": ("F", "F"), "xi2": ("F", "F")},
    "v1": {"xi1": ("F", "F"), "xi2": ("F", "F")},
    "v2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
    "v3": {"xi1": ("F", "F"), "xi2": ("F", "F")},
}


def quarter_model_point_loads():
    """Return the two half-loads acting on the quarter-shell boundaries.

    Each equatorial load point is shared by two adjacent quarters. Therefore,
    a physical full-model load P contributes P/2 at each loaded boundary of
    this quarter model.
    """
    return (
        ConcentratedForce(
            -SYMMETRY_LOAD_FRACTION, 0.0, 0.0,
            PHI_EQUATOR, THETA_INWARD, is_local=False,
        ),
        ConcentratedForce(
            0.0, SYMMETRY_LOAD_FRACTION, 0.0,
            PHI_EQUATOR, THETA_OUTWARD, is_local=False,
        ),
    )


def residual(state, internal_force, external_force, regularization):
    force = internal_force(jnp.asarray(state[:-1]))
    return (np.asarray(force) + external_force * state[-1]
            + regularization * np.asarray(state[:-1]))


def jacobian(state, force_and_tangent, external_force, regularization):
    _, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    tangent = np.asarray(tangent) + regularization * np.eye(len(state) - 1)
    return np.column_stack((tangent, external_force))


def residual_and_jacobian(state, force_and_tangent, external_force,
                          regularization):
    """Evaluate regularized equilibrium force and tangent in one JAX call."""
    force, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    coefficients = np.asarray(state[:-1])
    residue = (np.asarray(force) + external_force * state[-1]
               + regularization * coefficients)
    tangent = np.asarray(tangent) + regularization * np.eye(coefficients.size)
    return residue, np.column_stack((tangent, external_force))


def create_shell(n_modes=12):
    """Return the quarter-shell model and its EAS approximation field."""
    radius, thickness = 10.0, 0.08  # inches
    hole_angle = np.deg2rad(18.0)
    domain = RectangularMidSurfaceDomain(hole_angle, np.pi / 2, 0.0, np.pi / 2)
    expansion_size = {
        field: (n_modes, n_modes)
        for field in ("u1", "u2", "u3", "v1", "v2", "v3")
    }
    displacement = EigenFunctionExpansion(
        expansion_size, domain, BOUNDARY_CONDITIONS
    )

    # A single orthotropic ply, with its stiff direction circumferential.
    # Its normalized thickness is 2.0 because Lamina uses [-1, 1].
    # xi1 follows a meridian and xi2 follows a parallel of latitude. The
    # benchmark places E11 in the circumferential direction, parallel to the
    # equator, so material direction 1 is rotated from xi1 to xi2 by pi/2.
    ply = Lamina(
        E_11=20.46e6, E_22=4.092e6, E_33=4.092e6,
        nu_12=0.313, nu_13=0.313, nu_23=0.313,
        G_12=2.53704e6, G_13=2.53704e6, G_23=1.26852e6,
        density=1.0, angle=np.pi / 2, thickness=2.0,
    )
    thickness_law = ConstantThickness(thickness)
    material = LaminateOrthotropicMaterial([ply], thickness_law)
    geometry = MidSurfaceGeometry(sym.Matrix([
        radius * sym.sin(xi1_) * sym.cos(xi2_),
        radius * sym.sin(xi1_) * sym.sin(xi2_),
        radius * sym.cos(xi1_),
    ]))
    # Shell stores one load object, while the actual external-force vector is
    # assembled from both symmetry half-loads below.
    placeholder = quarter_model_point_loads()[0]
    shell = Shell(geometry, thickness_law, domain, material, displacement, placeholder)
    eas_conditions = {"eas": {"xi1": ("F", "F"), "xi2": ("F", "F")}}
    eas_field = EasExpansion({"eas": (n_modes, n_modes)}, domain, eas_conditions)
    return shell, eas_field


def external_force_vector(shell):
    """Assemble both half-loads for a unit physical full-model force P."""
    force = np.zeros(shell.displacement_expansion.number_of_degrees_of_freedom())
    original_load = shell.load
    try:
        for load in quarter_model_point_loads():
            shell.load = load
            force += tensor_derivative(load_energy(shell), 0)
    finally:
        shell.load = original_load
    return force


def output_results(shell, state):
    """Return physical full-model force P and inward pinched displacement."""
    coefficients = state[:-1]
    fields = shell.displacement_expansion(coefficients, PHI_EQUATOR, THETA_INWARD)
    reciprocal = shell.mid_surface_geometry.reciprocal_base(PHI_EQUATOR, THETA_INWARD)
    displacement = sum(fields[index] * reciprocal[index] for index in range(3))
    return (float(state[-1]), float(-np.asarray(displacement[0])),
            "Force P [lb]", "Inward radial displacement [in]")


def main():
    shell, eas_field = create_shell(MODES)

    external_force = external_force_vector(shell)
    internal_force, force_and_tangent = fsdt7_strain_energy_internal_force_tangent_matrix_jax(
        shell, eas_field, INTEGRATION, INTEGRATION, INTEGRATION
    )
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    internal_force(np.zeros(n_dof))
    force_and_tangent(np.zeros(n_dof))

    # Compile the JAX kernels before opening the Qt window. A window created
    # before these blocking calls is reported as unresponsive by Windows.
    plotter = None
    if not NO_ANIMATION:
        plotter = NonlinearAnalysisPlotter(
            "Force P [lb]", "Inward radial displacement [in]",
            reference=load_pinched_hemisphere_reference_curves(),
            shell=shell, grid_shape=(45, 45),
            displacement_scale=DEFORMATION_SCALE,
            update_interval=PLOT_UPDATE_INTERVAL,
        )

    results = ResultsWriter.from_script(
        __file__, tags=(f"m{MODES}", f"q{INTEGRATION}")
    )
    # A new run with the same discretization replaces its previous record.
    # Every accepted point is then appended immediately, so a stopped run is
    # still recoverable from the JSONL file.
    if results.path.exists():
        results.path.unlink()
    output = results.wrap_output(
        lambda state, *unused: output_results(shell, state)
    )
    print(f"Saving accepted continuation points to {results.path}")

    bounds = np.empty((n_dof + 1, 2))
    bounds[:-1] = (-1.0e5, 1.0e5)
    bounds[-1] = (-10.0, MAXIMUM_LOAD)
    model = {
        "n": n_dof, "p": 1,
        "residue": lambda state, *unused: residual(
            state, internal_force, external_force, REGULARIZATION),
        "jacobian": lambda state, *unused: jacobian(
            state, force_and_tangent, external_force, REGULARIZATION),
        "evaluate": lambda state, *unused: residual_and_jacobian(
            state, force_and_tangent, external_force, REGULARIZATION),
        "stability_check": shell_stability_symmetric,
        "boundary": bounds,
        "output_function": output,
        "plotter": plotter,
    }
    continuation = Continuation2(model, ContinuationOptions(
            combined_evaluation=True,
            tangent_method=TANGENT_METHOD,
            jacobian_update_interval=JACOBIAN_UPDATE_INTERVAL,
            stability_check_interval=STABILITY_CHECK_INTERVAL,
    ))
    continuation.parameters.update({
        "tol1": RESIDUAL_TOLERANCE,
        "tol2": INCREMENT_TOLERANCE,
        "index1": 0, "index2": -1,
        "cont_max": MAX_STEPS,
        "h_min": MINIMUM_STEP,
        "h_max": MAXIMUM_STEP,
        "h0": INITIAL_STEP,
        "i_control": TARGET_NEWTON_ITERATIONS,
        "i_max": 10, "min_param_component": 0.05,
        "plot_real_time": not NO_ANIMATION,
    })

    # A small nonzero load avoids a singular orientation at the first point.
    state = np.zeros(n_dof + 1)
    state[-1] = 1.0
    tangent = continuation.tangent_vector(continuation.evaluate(state)[1])
    if tangent[-1] < 0:
        tangent = -tangent
    continuation.continue_branch(state, tangent, 1.0, "Branch1")

    curve_path = ResultsWriter.export_equilibrium_path(results.path)
    print(f"Equilibrium path exported to {curve_path}")

    if not NO_ANIMATION:
        plotter.show()


if __name__ == "__main__":
    main()

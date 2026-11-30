"""Large-rotation response of an asymmetric cross-ply plate strip.

Manuscript case: Section 3.1, seven-parameter FSDT7-EAS formulation.

Benchmark source: Kreja and Schmidt (2006),
DOI 10.1016/j.ijnonlinmec.2005.06.009. Earlier studies include Sun and Chin
(1988), Reddy (1990), and Basar et al. (1993).

The default run uses eight trial functions in each direction for all six
kinematic fields, giving 384 displacement degrees of freedom. In ShellPy,
``integration=8`` means eight integration subintervals; a four-point Gauss
rule is applied inside every subinterval.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import jax.numpy as jnp
import numpy as np
import sympy as sym

from shellpy import (
    ConstantThickness, MidSurfaceGeometry, RectangularMidSurfaceDomain,
    Shell, xi1_, xi2_,
)
from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy.fsdt6.load_energy import load_energy
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.fsdt7_eas_jax import fsdt7_strain_energy_internal_force_tangent_matrix_jax
from shellpy.materials.laminate_orthotropic_material import (
    Lamina, LaminateOrthotropicMaterial,
)
from shellpy.shell_loads.shell_conservative_load import PressureLoad
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.utils import ResultsWriter, shell_stability_symmetric
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


REFERENCE_PATH = Path(__file__).with_name(
    "references"
) / (
    "asymmetric_cross_ply_plate_strip_kreja_schmidt_2006.txt"
)

# Reproducible manuscript configuration.  Edit these values directly when a
# different discretization is needed; the result filename records modes and
# quadrature through ResultsWriter.
MODES = 8
INTEGRATION = 8
MAX_STEPS = 8000
PLOT_EVERY = 1
DEFORMATION_SCALE = 1.0
NO_ANIMATION = False
TANGENT_METHOD = "qr"
JACOBIAN_UPDATE_INTERVAL = 1
STABILITY_CHECK_INTERVAL = 1


def create_shell(n_modes=8):
    """Build the complete seven-parameter EAS plate model.

    This public constructor also supports reduced models in the test suite.
    All physical properties remain visible here in the example file.
    """
    length = 9.0
    width = 1.5
    thickness = 0.04

    domain = RectangularMidSurfaceDomain(0.0, 1.0, 0.0, 1.0)
    expansion_size = {
        field: (n_modes, n_modes)
        for field in ("u1", "u2", "u3", "v1", "v2", "v3")
    }
    boundary_conditions = {
        "u1": {"xi1": ("S", "F"), "xi2": ("F", "F")},
        "u2": {"xi1": ("S", "F"), "xi2": ("F", "F")},
        "u3": {"xi1": ("S", "S"), "xi2": ("F", "F")},
        "v1": {"xi1": ("F", "F"), "xi2": ("F", "F")},
        "v2": {"xi1": ("F", "F"), "xi2": ("F", "F")},
        "v3": {"xi1": ("F", "F"), "xi2": ("F", "F")},
    }
    displacement_field = EigenFunctionExpansion(
        expansion_size, domain, boundary_conditions
    )

    elastic_properties = {
        "E_11": 2.0e7, "E_22": 1.4e6, "E_33": 1.4e6,
        "nu_12": 0.30, "nu_13": 0.30, "nu_23": 0.30,
        "G_12": 0.7e6, "G_13": 0.7e6, "G_23": 0.7e6,
        "density": 1.0,
    }
    # Lamina thicknesses are normalized over [-1, 1]. Each of the two equal
    # plies therefore has normalized thickness 1.0.
    ply_90 = Lamina(**elastic_properties, angle=np.pi / 2, thickness=1.0)
    ply_0 = Lamina(**elastic_properties, angle=0.0, thickness=1.0)
    thickness_law = ConstantThickness(thickness)
    material = LaminateOrthotropicMaterial([ply_90, ply_0], thickness_law)

    position_vector = sym.Matrix([length * xi1_, width * xi2_, 0])
    geometry = MidSurfaceGeometry(position_vector)
    shell = Shell(
        geometry, thickness_law, domain, material, displacement_field,
        PressureLoad(-1.0),
    )
    eas_conditions = {"eas": {"xi1": ("F", "F"), "xi2": ("F", "F")}}
    eas_field = EasExpansion({"eas": (n_modes, n_modes)}, domain, eas_conditions)
    return shell, eas_field, thickness


def residual(state, internal_force, external_force):
    """Return equilibrium equations for displacement and load parameter."""
    force = internal_force(jnp.asarray(state[:-1]))
    return np.asarray(force) + external_force * state[-1]


def jacobian(state, force_and_tangent, external_force):
    """Return the structural tangent with the external-load column."""
    _, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    return np.column_stack((np.asarray(tangent), external_force))


def residual_and_jacobian(state, force_and_tangent, external_force):
    """Evaluate internal force and tangent in one compiled JAX call."""
    force, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    equilibrium = np.asarray(force) + external_force * state[-1]
    return equilibrium, np.column_stack((np.asarray(tangent), external_force))


def output_results(shell, thickness, state):
    """Return normalized center deflection and applied pressure."""
    fields = shell.displacement_expansion(state[:-1], 0.5, 0.5)
    reciprocal_base = shell.mid_surface_geometry.reciprocal_base(0.5, 0.5)
    displacement = sum(fields[i] * reciprocal_base[i] for i in range(3))
    return (
        float(-np.asarray(displacement[2]) / thickness),
        float(state[-1]),
        "Normalized central deflection (v/h)",
        "Pressure load [lb/in²]",
    )


if __name__ == "__main__":
    # Geometry, laminate, Ritz expansion, and conservative pressure.
    shell, eas_field, thickness = create_shell(MODES)
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    # Generalized external force and compiled internal force/tangent.
    external_force = tensor_derivative(load_energy(shell), 0)
    internal_force, force_and_tangent = (
        fsdt7_strain_energy_internal_force_tangent_matrix_jax(
            shell, eas_field, INTEGRATION, INTEGRATION, INTEGRATION,
        )
    )
    force_and_tangent(jnp.zeros(n_dof))

    results = ResultsWriter.from_script(
        __file__, tags=(f"m{MODES}", f"q{INTEGRATION}")
    )
    if results.path.exists():
        results.path.unlink()
    output = results.wrap_output(
        lambda state, *unused: output_results(shell, thickness, state)
    )
    print(f"Saving accepted continuation points to {results.path}")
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

    # The last unknown is the pressure magnitude in lb/in².
    continuation_boundary = np.empty((n_dof + 1, 2))
    continuation_boundary[:-1] = (-1.0e5, 1.0e5)
    continuation_boundary[-1] = (-1.0, 7.0)

    continuation_model = {
        "n": n_dof,
        "p": 1,
        "residue": lambda state, *unused: residual(
            state, internal_force, external_force
        ),
        "jacobian": lambda state, *unused: jacobian(
            state, force_and_tangent, external_force
        ),
        "evaluate": lambda state, *unused: residual_and_jacobian(
            state, force_and_tangent, external_force
        ),
        "stability_check": shell_stability_symmetric,
        "boundary": continuation_boundary,
        "output_function": output,
        "plotter": plotter,
    }
    continuation = Continuation2(
        continuation_model,
        ContinuationOptions(
            combined_evaluation=True,
            tangent_method=TANGENT_METHOD,
            jacobian_update_interval=JACOBIAN_UPDATE_INTERVAL,
            stability_check_interval=STABILITY_CHECK_INTERVAL,
        ),
    )
    continuation.parameters.update({
        "tol1": 1.0e-5,
        "tol2": 1.0e-5,
        "index1": 0,
        "index2": -1,
        "cont_max": MAX_STEPS,
        "h0": 0.1,
        "h_max": 10.0,
        "i_max": 15,
        "i_control": 5,
        "plot_real_time": not NO_ANIMATION,
    })

    # The unloaded configuration is an exact equilibrium point.
    initial_state = np.zeros(n_dof + 1)
    _, initial_jacobian = continuation.evaluate(initial_state)
    initial_tangent = continuation.tangent_vector(initial_jacobian)
    if initial_tangent[-1] < 0:
        initial_tangent = -initial_tangent

    continuation.continue_branch(
        initial_state, initial_tangent, 1.0, "Branch1"
    )

    curve_path = ResultsWriter.export_equilibrium_path(results.path)
    print(f"Exported equilibrium path to {curve_path}")

    if plotter is not None:
        plotter.show()

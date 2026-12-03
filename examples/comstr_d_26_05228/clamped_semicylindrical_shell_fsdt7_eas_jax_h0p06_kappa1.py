"""Shear-factor sensitivity of the thicker clamped semicylinder.

The model reproduces the h=0.06 m sensitivity case in Section 3.5 with the
seven-parameter FSDT7-EAS formulation and sets all transverse-shear correction
factors to one. The displacement and EAS approximations contain 12 modes in
each direction, and the integration uses 10 x 10 x 8 subintervals.

Benchmark source: Problem 6 of Sze, Liu, and Lo (2004),
DOI 10.1016/j.finel.2003.11.001.

Symmetry reduces the shell to one quarter.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import sympy as sym
import numpy as np

import jax
import jax.numpy as jnp

from shellpy.continuationpy import Continuation2, ContinuationOptions

# Double precision is required for continuation and stability calculations.
jax.config.update("jax_enable_x64", True)

from shellpy.expansions import EnrichedCosineExpansion, EigenFunctionExpansion
from shellpy.fsdt6 import load_energy
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.fsdt7_eas_jax.jax_strain_energy import fsdt7_strain_energy_internal_force_tangent_matrix_jax
from shellpy.numeric_integration.gauss_integral import gauss_weights_simple_integral
from shellpy.utils import shell_stability_symmetric
from shellpy import RectangularMidSurfaceDomain
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy import Shell
from shellpy import ConstantThickness
from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.visualization import NonlinearAnalysisPlotter

try:
    from .postprocessing.semicylindrical_shell_reference_curves import (
        load_clamped_semicylindrical_shell_reference_curves,
    )
except ImportError:  # Direct execution from this directory.
    from postprocessing.semicylindrical_shell_reference_curves import (
        load_clamped_semicylindrical_shell_reference_curves,
    )


RESULTS_PATH = (
    Path(__file__).with_name("results") /
    "reviewer_studies" / "semicylinder_shear_factor" /
    (
    "clamped_semicylindrical_shell_fsdt7_eas_jax__"
    "12modos_12eas_kappa1_10_10_8_h0.06.txt"
    )
)

# Reproducible sensitivity configuration. The result filename records every
# numerical parameter changed from the main semicylinder analysis.
DISPLACEMENT_MODES = 12
EAS_MODES = 12
INTEGRATION_X = 10
INTEGRATION_Y = 10
INTEGRATION_Z = 8
SHEAR_CORRECTION_FACTORS = (1.0, 1.0, 1.0)
MAX_STEPS = 10000
BASIS = "enriched"
INITIAL_STEP = 1.0e-3
MAXIMUM_STEP = 10.0
MINIMUM_STEP = 1.0e-6
TARGET_NEWTON_ITERATIONS = 5
MAX_NEWTON_ITERATIONS = 10
RESIDUAL_TOLERANCE = 1.0e-7
INCREMENT_TOLERANCE = 1.0e-7
REGULARIZATION = 1.0e-4
MIN_PARAM_COMPONENT = 1.0e-3
INITIAL_LOAD_FACTOR = 2.0e-3
MAXIMUM_LOAD_FACTOR = 1.6
TANGENT_METHOD = "bordered"
PLOT_EVERY = 1
DEFORMATION_SCALE = 1.0
NO_ANIMATION = True


def residual(state, internal_force, external_force, regularization):
    """Return regularized equilibrium equations."""
    coefficients = np.asarray(state[:-1])
    force = internal_force(jnp.asarray(coefficients))
    return (np.asarray(force) + external_force * state[-1]
            + regularization * coefficients)


def jacobian(state, force_and_tangent, external_force, regularization):
    """Return the regularized continuation Jacobian."""
    _, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    tangent = np.asarray(tangent) + regularization * np.eye(len(state) - 1)
    return np.column_stack((tangent, external_force))


def residual_and_jacobian(state, force_and_tangent, external_force,
                          regularization):
    """Return regularized residual and tangent from one JAX evaluation."""
    coefficients = np.asarray(state[:-1])
    force, tangent = force_and_tangent(jnp.asarray(coefficients))
    equilibrium = (np.asarray(force) + external_force * state[-1]
                   + regularization * coefficients)
    tangent = np.asarray(tangent) + regularization * np.eye(coefficients.size)
    return equilibrium, np.column_stack((tangent, external_force))


def output_results(shell, xi1, xi2, x, *args):
    """Return tip displacement and load factor and append them to the text file."""
    u = x[:-1]
    p = x[-1]
    U = shell.displacement_expansion(u, xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    U = U[0] * N1 + U[1] * N2 + U[2] * N3

    u_z = float(-U[2])
    # The quarter-model load factor corresponds to the total benchmark load
    # in MN; multiply by 1000 to store the same kN units used in the article.
    p_val = 1000.0 * float(p)
    with RESULTS_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{u_z:.8e}\t{p_val:.8e}\n")
    return -U[2], p_val, "u_z", "P [kN]"


if __name__ == "__main__":
    # The reproducible configuration is declared above; edit it directly.

    print(f"Matplotlib backend: {matplotlib.get_backend()}")

    integration_x = INTEGRATION_X
    integration_y = INTEGRATION_Y
    integration_z = INTEGRATION_Z

    R = 1.016
    L = 3.048
    h = 0.06

    density = 1

    # Use physical material units so force residuals have a meaningful scale.
    E = 2.0685E7
    nu = 0.3

    # Concentrated load in the global transverse direction.
    load = ConcentratedForce(0, 0, -500.0, 1, 0, is_local=False)

    rectangular_domain = RectangularMidSurfaceDomain(0, 1, 0, np.pi / 2)

    n_modes = DISPLACEMENT_MODES

    expansion_size = {"u1": (n_modes, n_modes),
                      "u2": (n_modes, n_modes),
                      "u3": (n_modes, n_modes),
                      "v1": (n_modes, n_modes),
                      "v2": (n_modes, n_modes),
                      "v3": (n_modes, n_modes)}

    boundary_conditions_u1 = {"xi1": ("S", "F"), "xi2": ("F", "F")}
    boundary_conditions_u2 = {"xi1": ("S", "F"), "xi2": ("S", "S")}
    boundary_conditions_u3 = {"xi1": ("C", "F"), "xi2": ("FC", "FC")}
    boundary_conditions_v1 = {"xi1": ("S", "F"), "xi2": ("F", "F")}
    boundary_conditions_v2 = {"xi1": ("S", "F"), "xi2": ("S", "S")}
    boundary_conditions_v3 = {"xi1": ("S", "F"), "xi2": ("F", "F")}

    boundary_conditions = {"u1": boundary_conditions_u1,
                           "u2": boundary_conditions_u2,
                           "u3": boundary_conditions_u3,
                           "v1": boundary_conditions_v1,
                           "v2": boundary_conditions_v2,
                           "v3": boundary_conditions_v3}

    if BASIS == "eigen":
        displacement_field = EigenFunctionExpansion(
            expansion_size, rectangular_domain, boundary_conditions
        )
    else:
        displacement_field = EnrichedCosineExpansion(
            expansion_size, rectangular_domain, boundary_conditions
        )

    eas_field = EasExpansion({"eas": (EAS_MODES, EAS_MODES)}, rectangular_domain,
                             {"eas": {"xi1": ("F", "F"), "xi2": ("F", "F")}})

    R_ = sym.Matrix([xi1_ * L, R * sym.sin(xi2_), R * sym.cos(xi2_)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    plotter = None
    if not NO_ANIMATION:
        plotter = NonlinearAnalysisPlotter(
            "u_z", "P",
            reference=load_clamped_semicylindrical_shell_reference_curves(),
            shell=shell,
            grid_shape=(50, 50),
            displacement_scale=DEFORMATION_SCALE,
            update_interval=PLOT_EVERY,
        )

    external_energy = load_energy(shell)
    external_force = tensor_derivative(external_energy, 0)

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    # Draw the undeformed shell and the zero-load point before JAX starts its
    # first compilation.  The GUI therefore contains useful information even
    # while the expensive full model is being prepared.
    if plotter is not None:
        plotter.set_branch(
            "Branch1", [0.0], [0.0], state=np.zeros(n_dof + 1)
        )

    print("Preparing and compiling the JAX model; this may take several seconds...")
    internal_force, force_and_tangent = fsdt7_strain_energy_internal_force_tangent_matrix_jax(
        shell, eas_field, integration_x, integration_y, integration_z,
        gauss_weights_simple_integral,
        shear_correction_factors=SHEAR_CORRECTION_FACTORS,
    )

    # Compile both kernels before starting the interactive continuation loop.
    internal_force(jnp.zeros(n_dof))
    force_and_tangent(jnp.zeros(n_dof))
    print("JAX model compiled successfully; starting continuation...")
    if plotter is not None:
        plotter.refresh()

    residue = lambda state, *unused: residual(
        state, internal_force, external_force, REGULARIZATION
    )
    tangent_matrix = lambda state, *unused: jacobian(
        state, force_and_tangent, external_force, REGULARIZATION
    )
    # This monotonic sensitivity run does not perform stability classification.
    stability = lambda *unused: (1.0, None)
    output = lambda u, *args: output_results(shell, 1, 0, u, *args)

    continuation_boundary = np.zeros((n_dof + 1, 2))
    continuation_boundary[:-1, 0] = -100000
    continuation_boundary[:-1, 1] = 100000
    continuation_boundary[-1, 0] = -0.1
    continuation_boundary[-1, 1] = MAXIMUM_LOAD_FACTOR

    continuation_model = {'n': n_dof,
                          'p': 1,
                          'residue': residue,
                          'jacobian': tangent_matrix,
                          'evaluate': lambda u, *args: residual_and_jacobian(
                              u, force_and_tangent, external_force,
                              REGULARIZATION),
                          'stability_check': stability,
                          'boundary': continuation_boundary,
                          'output_function': output,
                          'plotter': plotter}

    # These conservative optimizations avoid duplicated JAX work and replace
    # subsequent full QR factorizations with an equivalent bordered solve.
    continuation = Continuation2(
        continuation_model,
        ContinuationOptions(
            combined_evaluation=True,
            tangent_method=TANGENT_METHOD,
            jacobian_update_interval=1,
            stability_check_interval=MAX_STEPS + 1,
        ),
    )

    # Continuation tolerances and step controls.
    continuation.parameters.update({
        'tol1': RESIDUAL_TOLERANCE,
        'tol2': INCREMENT_TOLERANCE,
        'index1': 0,
        'index2': -1,
        'cont_max': MAX_STEPS,
        'plot_real_time': not NO_ANIMATION,
        'i_control': TARGET_NEWTON_ITERATIONS,
        'i_max': MAX_NEWTON_ITERATIONS,
        'h_min': MINIMUM_STEP,
        'h0': INITIAL_STEP,
        'h_max': MAXIMUM_STEP,
        'min_param_component': MIN_PARAM_COMPONENT,
    })

    u0 = np.zeros(continuation_model['n'] + continuation_model['p'])
    u0[-1] = INITIAL_LOAD_FACTOR
    J0 = continuation.evaluate(u0)[1]
    t0 = continuation.tangent_vector(J0)

    # Orient the initial tangent toward increasing load, as in the hemisphere case.
    if t0[-1] < 0:
        t0 = -t0
    w0 = 1

    print(
        "Continuation settings: "
        f"basis={BASIS}, integration={INTEGRATION_X}x{INTEGRATION_Y}x{INTEGRATION_Z}, "
        f"kappa={SHEAR_CORRECTION_FACTORS}, regularization={REGULARIZATION:g}, "
        f"h0={INITIAL_STEP:g}, hmax={MAXIMUM_STEP:g}, "
        f"initial load factor={INITIAL_LOAD_FACTOR:g}, "
        f"maximum load factor={MAXIMUM_LOAD_FACTOR:g}"
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        f.write("displacement_uz\tload_P\n")
    print("-------- Results file initialized; saving each accepted point. --------")

    continuation.continue_branch(u0, t0, w0, 'Branch1')

    if plotter is not None:
        plotter.show()

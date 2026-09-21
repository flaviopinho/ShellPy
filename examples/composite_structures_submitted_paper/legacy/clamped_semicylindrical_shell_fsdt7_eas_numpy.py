"""Reduced tensor-based FSDT7-EAS model of the pinched semicylinder.

The geometry and loading follow the benchmark of Sze, Liu, and Lo (2004),
which is used in Section 3.5 of the seven-parameter manuscript. This file is
kept as a small non-JAX example for inspecting the EAS assembly. Its six by
six expansion is intentionally smaller than the 12 by 12 manuscript model in
``../clamped_semicylindrical_shell_fsdt7_eas_jax.py``.

Benchmark DOI: 10.1016/j.finel.2003.11.001.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import sympy as sym
import numpy as np

from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.fsdt6 import load_energy
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.fsdt7_eas.internal_force_vector import internal_force_vector
from shellpy.fsdt7_eas.tangent_stiffness_matrix import tangent_stiffness_matrix
from shellpy.fsdt7_eas._compute_constant_shell_matrices import compute_constant_shell_matrices
from shellpy.numeric_integration.gauss_integral import gauss_weights_simple_integral
from shellpy.utils.residue_jacobian_stability import shell_stability
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy import RectangularMidSurfaceDomain
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy import Shell
from shellpy import ConstantThickness
from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


REFERENCE_PATH = (
    Path(__file__).parents[1] / "references" /
    "clamped_semicylindrical_shell_sze_liu_lo_2004_abaqus_s4r.txt"
)


def residual_and_jacobian(
    state, shell, eas_field, F_ext, nx, ny, nz, constant_matrices
):
    """Evaluate force and tangent with one precomputed EAS geometry cache."""
    coefficients = state[:-1]
    internal = internal_force_vector(
        coefficients, shell, eas_field, nx, ny, nz,
        constant_matrices=constant_matrices,
    )
    tangent = tangent_stiffness_matrix(
        coefficients, shell, eas_field, nx, ny, nz,
        constant_matrices=constant_matrices,
    )
    return internal + F_ext * state[-1], np.column_stack((tangent, F_ext))


def output_results(shell, xi1, xi2, x, *args):
    """Return the monitored displacement and continuation load parameter."""
    u = x[:-1]
    p = x[-1]
    U = shell.displacement_expansion(u, xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    U = U[0] * N1 + U[1] * N2 + U[2] * N3

    return -U[2], p, "u_z", "P"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--plot-every", type=int, default=1,
                        help="Refresh the animation every N accepted points")
    options = parser.parse_args()
    integral_x = 5
    integral_y = 5
    integral_z = 4

    R = 1.016
    L = 3.048
    h = 0.03

    density = 1

    E1 = 2.0685E7
    E = 1
    nu = 0.3

    load = ConcentratedForce(0, 0, -500 / E1, 1, 0)

    rectangular_domain = RectangularMidSurfaceDomain(0, 1, 0, np.pi / 2)

    n_modes_xi2 = 6
    n_modes_xi1 = 6

    expansion_size = {"u1": (n_modes_xi1, n_modes_xi2),
                      "u2": (n_modes_xi1, n_modes_xi2),
                      "u3": (n_modes_xi1, n_modes_xi2),
                      "v1": (n_modes_xi1, n_modes_xi2),
                      "v2": (n_modes_xi1, n_modes_xi2),
                      "v3": (n_modes_xi1, n_modes_xi2)}

    boundary_conditions_u1 = {"xi1": ("S", "F"),
                              "xi2": ("F", "F")}
    boundary_conditions_u2 = {"xi1": ("S", "F"),
                              "xi2": ("S", "S")}
    boundary_conditions_u3 = {"xi1": ("C", "F"),
                              "xi2": ("FC", "FC")}

    boundary_conditions_v1 = {"xi1": ("S", "F"),
                              "xi2": ("F", "F")}
    boundary_conditions_v2 = {"xi1": ("S", "F"),
                              "xi2": ("S", "S")}
    boundary_conditions_v3 = {"xi1": ("F", "F"),
                              "xi2": ("F", "F")}

    boundary_conditions = {"u1": boundary_conditions_u1,
                           "u2": boundary_conditions_u2,
                           "u3": boundary_conditions_u3,
                           "v1": boundary_conditions_v1,
                           "v2": boundary_conditions_v2,
                           "v3": boundary_conditions_v3}

    # displacement_field = EnrichedCosineExpansion(expansion_size, rectangular_domain, boundary_conditions)
    displacement_field = EigenFunctionExpansion(expansion_size, rectangular_domain, boundary_conditions)
    # displacement_field = GenericPolynomialSeries(np.polynomial.Legendre, expansion_size, rectangular_domain, boundary_conditions)

    eas_field = EasExpansion({"eas": (n_modes_xi1, n_modes_xi2)}, rectangular_domain,
                             {"eas": {"xi1": ("F", "F"), "xi2": ("F", "F")}})

    R_ = sym.Matrix([xi1_ * L, R * sym.sin(xi2_), R * sym.cos(xi2_)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    U_ext = load_energy(shell)
    F_ext = tensor_derivative(U_ext, 0)

    # Build geometry, constitutive tensors, and EAS operators once. They are
    # independent of the displacement and must not be rebuilt in Newton's loop.
    constant_matrices = compute_constant_shell_matrices(
        shell, eas_field, integral_x, integral_y, integral_z,
        gauss_weights_simple_integral,
    )

    # Number of degrees of freedom
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    # Number of variables (degrees of freedom)
    n = displacement_field.number_of_degrees_of_freedom()
    # Number of parameters (external loading factor)
    p = 1

    # Define functions for residual, Jacobian, stability, and output.
    residue = lambda u, *args: residual_and_jacobian(
        u, shell, eas_field, F_ext, integral_x, integral_y, integral_z,
        constant_matrices,
    )[0]
    jacobian = lambda u, *args: residual_and_jacobian(
        u, shell, eas_field, F_ext, integral_x, integral_y, integral_z,
        constant_matrices,
    )[1]
    stability = shell_stability
    output = lambda u, *args: output_results(shell, 1, 0, u, *args)
    plotter = NonlinearAnalysisPlotter(
        "u_z", "P",
        reference=ReferenceCurve.from_file(
            REFERENCE_PATH, delimiter=";", y_scale=1 / 1000,
            label="Sze, Liu, and Lo (2004), Abaqus S4R",
        ),
        shell=shell,
        grid_shape=(50, 50),
        update_interval=options.plot_every,
    )

    # Bounds for generalized coordinates and the load parameter.
    continuation_boundary = np.zeros((n + p, 2))
    continuation_boundary[:-1, 0] = -100000
    continuation_boundary[:-1, 1] = 100000
    continuation_boundary[-1, 0] = -0.1
    continuation_boundary[-1, 1] = 1.6

    # Continuation model.
    continuation_model = {'n': n,
                          'p': 1,
                          'residue': residue,
                          'jacobian': jacobian,
                          'evaluate': lambda u, *args: residual_and_jacobian(
                              u, shell, eas_field, F_ext, integral_x, integral_y,
                              integral_z, constant_matrices),
                          'stability_check': stability,
                          'boundary': continuation_boundary,
                          'output_function': output,
                          'plotter': plotter}

    continuation = Continuation2(
        continuation_model,
        ContinuationOptions(
            combined_evaluation=True,
            tangent_method="qr",
            jacobian_update_interval=1,
            stability_check_interval=1,
        ),
    )
    continuation.parameters['tol2'] = 1E-7
    continuation.parameters['tol1'] = 1E-7
    continuation.parameters['index1'] = -1
    continuation.parameters['index2'] = 0
    continuation.parameters['cont_max'] = options.max_steps

    continuation.parameters['h_max'] = 10000
    continuation.parameters['h0'] = 0.01
    continuation.parameters['plot_real_time'] = True

    # Initial regular point.
    u0 = np.zeros(continuation_model['n'] + continuation_model['p'])
    u0[-1] = 0.0
    _, J0 = continuation.evaluate(u0)
    t0 = continuation.tangent_vector(J0)
    w0 = 1

    continuation.continue_branch(u0, t0, w0, 'Branch1')

    plotter.show()


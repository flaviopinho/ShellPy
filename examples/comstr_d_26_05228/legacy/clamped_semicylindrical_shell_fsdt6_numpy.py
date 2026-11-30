"""Reduced FSDT6 model of a clamped semicylindrical shell.

The geometry and loading are those of the unrestricted-rotation benchmark in
Sze, Liu, and Lo (2004), also used in Section 3.5 of the seven-parameter
manuscript. This script keeps the older tensor-based FSDT6 implementation and
a reduced expansion for quick experiments. It is not the 864-degree-of-
freedom manuscript discretization; ``../clamped_semicylindrical_shell_fsdt7_eas_jax.py`` is
the full seven-parameter manuscript example.

Benchmark DOI: 10.1016/j.finel.2003.11.001.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import sympy as sym
import numpy as np

from shellpy.continuationpy.continuation import Continuation
from shellpy.fsdt6 import load_energy, strain_energy
from shellpy.utils.residue_jacobian_stability import shell_jacobian, shell_residue, shell_stability
from shellpy.cache_decorator import clear_cache
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy import RectangularMidSurfaceDomain
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy import Shell
from shellpy import ConstantThickness
from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve
import dill

REFERENCE_PATH = (
    Path(__file__).parents[1] / "references" /
    "clamped_semicylindrical_shell_sze_liu_lo_2004_abaqus_s4r.txt"
)
CACHE_PATH = Path(__file__).with_name(
    "clamped_semicylindrical_shell_fsdt6_numpy.dill"
)


def output_results(shell, xi1, xi2, x, *args):
    """Return the monitored displacement and scaled load parameter."""
    u = x[:-1]
    p = x[-1]
    U = shell.displacement_expansion(u, xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    U = U[0] * N1 + U[1] * N2 + U[2] * N3

    return -U[2], p/2, "u_z", "P"

def create_shell():
    integral_x = 6
    integral_y = 6
    integral_z = 4

    R = 1.016
    L = 3.048
    h = 0.03

    density = 1

    E1 = 2.0685E7
    E = 1
    nu = 0.3

    load = ConcentratedForce(0, 0, -1000 / E1, 1, 0)

    rectangular_domain = RectangularMidSurfaceDomain(0, 1, 0, np.pi / 2)

    n_modes_xi2 = 3
    n_modes_xi1 = 3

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
    boundary_conditions_v3 = {"xi1": ("S", "F"),
                              "xi2": ("F", "F")}

    boundary_conditions = {"u1": boundary_conditions_u1,
                           "u2": boundary_conditions_u2,
                           "u3": boundary_conditions_u3,
                           "v1": boundary_conditions_v1,
                           "v2": boundary_conditions_v2,
                           "v3": boundary_conditions_v3}


    #displacement_field = EnrichedCosineExpansion(expansion_size, rectangular_domain, boundary_conditions)
    displacement_field = EigenFunctionExpansion(expansion_size, rectangular_domain, boundary_conditions)
    #displacement_field = GenericPolynomialSeries(np.polynomial.Legendre, expansion_size, rectangular_domain, boundary_conditions)

    R_ = sym.Matrix([xi1_ * L, R * sym.sin(xi2_), R * sym.cos(xi2_)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    U_ext = load_energy(shell)

    U2_int, U3_int, U4_int = strain_energy(shell, integral_x, integral_y, integral_z)

    clear_cache(shell)

    dill.settings['recurse'] = True

    with CACHE_PATH.open("wb") as f:
        dill.dump((shell, U_ext, U2_int, U3_int, U4_int), f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--plot-every", type=int, default=1,
                        help="Refresh the animation every N accepted points")
    options = parser.parse_args()

    if not CACHE_PATH.exists():
        print("Calculating shell")
        create_shell()

    with CACHE_PATH.open("rb") as f:
        shell, U_ext, U2_int, U3_int, U4_int = dill.load(f)

    # Number of generalized coordinates.
    n = shell.displacement_expansion.number_of_degrees_of_freedom()
    # Number of continuation parameters.
    p = 1

    div = 1
    F_ext = tensor_derivative(U_ext, 0)

    F2_int = tensor_derivative(U2_int, 0)
    F3_int = tensor_derivative(U3_int, 0)
    F4_int = tensor_derivative(U4_int, 0)

    J2_int = tensor_derivative(F2_int, 1)
    J3_int = tensor_derivative(F3_int, 1)
    J4_int = tensor_derivative(F4_int, 1)

    residue = lambda u, *args: shell_residue((F2_int, F3_int, F4_int), F_ext, u, *args)
    jacobian = lambda u, *args: shell_jacobian((J2_int, J3_int, J4_int), F_ext, u, *args)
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
    continuation_boundary[-1, 0] = -2
    continuation_boundary[-1, 1] = 10

    # Continuation model.
    continuation_model = {'n': n,
                          'p': 1,
                          'residue': residue,
                          'jacobian': jacobian,
                          'stability_check': stability,
                          'boundary': continuation_boundary,
                          'output_function': output,
                          'plotter': plotter}

    continuation = Continuation(continuation_model)
    continuation.parameters['tol2'] = 1E-9
    continuation.parameters['tol1'] = 1E-9
    continuation.parameters['index1'] = -1
    continuation.parameters['index2'] = 0
    continuation.parameters['cont_max'] = options.max_steps

    continuation.parameters['h_max'] = 100

    # Initial regular point.
    u0 = np.zeros(continuation_model['n'] + continuation_model['p'])
    u0[-1] = 0.01
    H0 = continuation.model['residue'](u0)
    J0 = continuation.model['jacobian'](u0)
    t0 = continuation.tangent_vector(J0)
    w0 = 1

    continuation.continue_branch(u0, t0, w0, 'Branch1')

    plotter.show()





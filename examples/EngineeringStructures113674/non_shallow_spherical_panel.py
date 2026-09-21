"""
This example analyzes the nonlinear behavior of a doubly curved shell
(a non shallow spherical panel) under a pressure load.  This shell has been
previously studied by Pinho et al. (DOI: 10.1016/j.engstruct.2021.113674).
This script determines the nonlinear static response.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")
import sympy as sym
import numpy as np

from shellpy.continuationpy.continuation import Continuation
from shellpy.utils.residue_jacobian_stability import (
    shell_jacobian, shell_residue, shell_stability_symmetric,
)
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy import RectangularMidSurfaceDomain
from shellpy.displacement_expansion import pinned

from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.koiter_tensor import koiter_load_energy, fast_koiter_strain_energy
from shellpy.tensor_derivatives import tensor_derivative

from shellpy.shell_loads.shell_conservative_load import PressureLoad
from shellpy import Shell
from shellpy import ConstantThickness
from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve

def non_shallow_sphere_panel_output_results(shell, xi1, xi2, x, *args):
    """Return normalized pressure and transverse displacement at the control point."""
    u = x[:-1]
    p = x[-1]
    U = shell.displacement_expansion(u, xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    U = U[0] * N1 + U[1] * N2 + U[2] * N3

    return p, U[2], "p (1E7)", "u_3(a/4,b/4)/h"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--plot-update-interval", type=int, default=1)
    options = parser.parse_args()
    print(f"Matplotlib backend: {matplotlib.get_backend()}")

    R = 0.1
    a = 0.1
    b = 0.1
    h = 0.001
    density = 7850

    E = 1
    E1 = 206E9
    nu = 0.3

    load = PressureLoad(-1E7 / E1)

    rectangular_domain = RectangularMidSurfaceDomain(0, a, 0, b)

    expansion_size = {"u1": (6, 6),
                      "u2": (6, 6),
                      "u3": (6, 6)}

    boundary_conditions = pinned

    mapping = []
    modes_xi1 = [2, 4, 6, 8, 10, 12, 14, 16]
    modes_xi2 = [1, 3, 5, 7, 9, 11, 13, 15]
    for i in range(expansion_size["u1"][0]):
        for j in range(expansion_size["u1"][1]):
            mapping.append(("u1", modes_xi1[i], modes_xi2[j]))

    modes_xi1 = [1, 3, 5, 7, 9, 11, 13, 15]
    modes_xi2 = [2, 4, 6, 8, 10, 12, 14, 16]
    for i in range(expansion_size["u2"][0]):
        for j in range(expansion_size["u2"][1]):
            mapping.append(("u2", modes_xi1[i], modes_xi2[j]))

    modes_xi1 = [1, 3, 5, 7, 9, 11, 13, 15]
    modes_xi2 = [1, 3, 5, 7, 9, 11, 13, 15]
    for i in range(expansion_size["u3"][0]):
        for j in range(expansion_size["u3"][1]):
            mapping.append(("u3", modes_xi1[i], modes_xi2[j]))

    displacement_field = EigenFunctionExpansion(expansion_size, rectangular_domain, boundary_conditions, mapping)
    # displacement_field = GenericPolynomialSeries(np.polynomial.Legendre, expansion_size, mid_surface_domain, boundary_conditions)

    R_ = sym.Matrix([xi1_, xi2_, sym.sqrt(R ** 2 - (xi1_ - a / 2) ** 2 - (xi2_ - b / 2) ** 2)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    U_ext = koiter_load_energy(shell)

    U2_int, U3_int, U4_int = fast_koiter_strain_energy(shell)
    #U2_int, U3_int, U4_int = koiter_strain_energy_large_rotations(shell)

    # Number of displacement variables.
    n = displacement_field.number_of_degrees_of_freedom()
    # Number of continuation parameters.
    p = 1

    div = E * h ** 2
    F_ext = tensor_derivative(U_ext, 0) / div

    F2_int = tensor_derivative(U2_int, 0) * h / div
    F3_int = tensor_derivative(U3_int, 0) * h ** 2 / div
    F4_int = tensor_derivative(U4_int, 0) * h ** 3 / div

    J2_int = tensor_derivative(F2_int, 1)
    J3_int = tensor_derivative(F3_int, 1)
    J4_int = tensor_derivative(F4_int, 1)

    residue = lambda u, *args: shell_residue((F2_int, F3_int, F4_int), F_ext, u, *args)
    jacobian = lambda u, *args: shell_jacobian((J2_int, J3_int, J4_int), F_ext, u, *args)
    stability = shell_stability_symmetric
    reference = ReferenceCurve.from_file(
        Path(__file__).with_name("non_shallow_sphere_abaqus.txt"),
        x_scale=1 / 100000, y_column=2, y_scale=1 / 0.001,
        label="Abaqus", skiprows=1,
    )
    reference = ReferenceCurve(reference.x[:440], reference.y[:440],
                               reference.label, reference.color, reference.linestyle)
    plotter = NonlinearAnalysisPlotter(
        "p (1E7)", "u_3(a/4,b/4)/h", reference=reference,
        shell=shell, displacement_scale=shell.thickness(), grid_shape=(30, 30),
        update_interval=options.plot_update_interval,
    )
    output = lambda u, *args: non_shallow_sphere_panel_output_results(
        shell, a / 4, b / 4, u, *args)

    # Bounds used to stop continuation outside the range of interest.
    continuation_boundary = np.zeros((n + p, 2))
    continuation_boundary[:-1, 0] = -1000
    continuation_boundary[:-1, 1] = 1000
    continuation_boundary[-1, 0] = -2
    continuation_boundary[-1, 1] = 2

    # Assemble the continuation model.
    continuation_model = {'n': n_dof,
                          'p': 1,
                          'residue': residue,
                          'jacobian': jacobian,
                          'stability_check': stability,
                          'boundary': continuation_boundary,
                          'output_function': output,
                          'plotter': plotter}

    continuation = Continuation(continuation_model)
    continuation.parameters['tol2'] = 0
    continuation.parameters['tol1'] = 1E-5
    continuation.parameters['index1'] = -1
    continuation.parameters['index2'] = mapping.index(('u3', 1, 1))

    continuation.parameters['h_max'] = 0.1
    continuation.parameters['cont_max'] = options.max_steps

    # Construct an initial regular point and tangent.
    u0 = np.zeros(continuation_model['n'] + continuation_model['p'])
    u0[-1] = 0.01
    H0, J0 = continuation.evaluate(u0)
    t0 = continuation.tangent_vector(J0)
    w0 = 1

    continuation.continue_branch(u0, t0, w0, 'Branch1')

    plotter.show()

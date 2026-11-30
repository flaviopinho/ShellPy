"""Clamped-hinged non-shallow circular arch under a crown force.

This six-parameter first-order shear-deformation model corresponds to Section
3.2 of the manuscript "Geometrically Nonlinear Analysis of Laminated
Composite Shells Under Large Deformations Using a 7-Parameter Ritz
Formulation". The benchmark was introduced by DaDeppo and Schmidt (1975)
and later studied with unrestricted rotations by Kreja and Schmidt (2006).
Source DOIs: 10.1115/1.3423736 and 10.1016/j.ijnonlinmec.2005.06.009.

The default model follows the manuscript: R=1, h=0.03384, b=2h, a 215-degree
opening angle, 20 trial functions along the arch, and a 50 x 1 x 4
integration discretization. The resulting model has 80 displacement degrees
of freedom.
"""

from pathlib import Path
import os

import matplotlib

# Use the Qt event loop for the interactive animation. Automated runs may
# override this choice through MPLBACKEND (for example, MPLBACKEND=Agg).
if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")
import sympy as sym
import numpy as np

from shellpy.continuationpy.continuation import Continuation
from shellpy.utils.residue_jacobian_stability import shell_jacobian, shell_residue, shell_stability
from shellpy.expansions.enriched_cosine_expansion import EnrichedCosineExpansion
from shellpy import RectangularMidSurfaceDomain
from shellpy.fsdt6.load_energy import load_energy

from shellpy.fsdt6.strain_energy import strain_energy
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy import Shell
from shellpy import ConstantThickness
from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve

def arc_output_results(shell, xi1, xi2, x, *args):
    """Return the crown displacement and continuation load parameter."""
    u = x[:-1]
    p = x[-1]
    U = shell.displacement_expansion(u, xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    U = U[0] * N1 + U[1] * N2 + U[2] * N3

    return -U[2], p, "u_3(pi/2, 0)", "P"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=10000,
                        help="Maximum number of continuation steps")
    parser.add_argument("--plot-every", type=int, default=1,
                        help="Refresh the animation every N accepted points")
    options = parser.parse_args()

    print(f"Matplotlib backend: {matplotlib.get_backend()}")
    integral_x = 50
    integral_y = 1
    integral_z = 4

    R = 1
    b = 2 * 3.384E-2
    alpha = 35 / 2 * (np.pi / 180)
    alpha1 = -alpha
    alpha2 = np.pi + alpha
    h = 3.384E-2

    In = b * h ** 3 / 12

    density = 1

    E = 1
    nu = 0

    div = (E * In) / R ** 2

    load = ConcentratedForce(0, 0, -1, np.pi / 2, 0)

    rectangular_domain = RectangularMidSurfaceDomain(alpha1, alpha2, -b / 2, b / 2)

    n_modes = 20
    expansion_size = {"u1": (n_modes, 1),
                      "u2": (0, 0),
                      "u3": (n_modes, 1),
                      "v1": (n_modes, 1),
                      "v2": (0, 0),
                      "v3": (n_modes, 1)}

    boundary_conditions_u1 = {"xi1": ("S", "S"),
                              "xi2": ("O", "O")}
    boundary_conditions_u2 = {"xi1": ("S", "S"),
                              "xi2": ("S", "S")}
    boundary_conditions_u3 = {"xi1": ("S", "C"),
                              "xi2": ("O", "O")}

    boundary_conditions_v1 = {"xi1": ("F", "S"),
                              "xi2": ("O", "O")}
    boundary_conditions_v2 = {"xi1": ("S", "S"),
                              "xi2": ("S", "S")}
    boundary_conditions_v3 = {"xi1": ("F", "S"),
                              "xi2": ("O", "O")}

    boundary_conditions = {"u1": boundary_conditions_u1,
                           "u2": boundary_conditions_u2,
                           "u3": boundary_conditions_u3,
                           "v1": boundary_conditions_v1,
                           "v2": boundary_conditions_v2,
                           "v3": boundary_conditions_v3}

    displacement_field = EnrichedCosineExpansion(expansion_size, rectangular_domain, boundary_conditions)
    #displacement_field = GenericPolynomialSeries(np.polynomial.Legendre, expansion_size, rectangular_domain, boundary_conditions)
    #displacement_field = EigenFunctionExpansion(expansion_size, rectangular_domain, boundary_conditions)


    R_ = sym.Matrix([-R * sym.cos(xi1_), xi2_, R * sym.sin(xi1_)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    U_ext = load_energy(shell)

    U2_int, U3_int, U4_int = strain_energy(shell, integral_x, integral_y, integral_z)

    # Number of generalized coordinates.
    n = displacement_field.number_of_degrees_of_freedom()
    # Number of continuation parameters.
    p = 1

    F_ext = tensor_derivative(U_ext, 0)

    F2_int = tensor_derivative(U2_int, 0) / div
    F3_int = tensor_derivative(U3_int, 0) / div
    F4_int = tensor_derivative(U4_int, 0) / div

    J2_int = tensor_derivative(F2_int, 1)
    J3_int = tensor_derivative(F3_int, 1)
    J4_int = tensor_derivative(F4_int, 1)

    residue = lambda u, *args: shell_residue((F2_int, F3_int, F4_int), F_ext, u, *args)
    jacobian = lambda u, *args: shell_jacobian((J2_int, J3_int, J4_int), F_ext, u, *args)
    stability = shell_stability
    output = lambda u, *args: arc_output_results(shell, np.pi / 2, 0, u, *args)
    plotter = NonlinearAnalysisPlotter(
        "u_3(pi/2, 0)", "P",
        reference=ReferenceCurve.from_file(
            Path(__file__).parents[1] / "references" / "clamped_hinged_circular_arch_kreja_schmidt_2006.csv", delimiter=",",
            label="Kreja and Schmidt (2006)",
        ),
        shell=shell,
        grid_shape=(100, 2),
        update_interval=options.plot_every,
    )

    # Bounds for generalized coordinates and the load parameter.
    continuation_boundary = np.zeros((n + p, 2))
    continuation_boundary[:-1, 0] = -100000
    continuation_boundary[:-1, 1] = 100000
    continuation_boundary[-1, 0] = -5
    continuation_boundary[-1, 1] = 15

    # Continuation model.
    continuation_model = {'n': n_dof,
                          'p': 1,
                          'residue': residue,
                          'jacobian': jacobian,
                          'stability_check': stability,
                          'boundary': continuation_boundary,
                          'output_function': output,
                          'plotter': plotter}

    continuation = Continuation(continuation_model)
    continuation.parameters['tol2'] = 1E-6
    continuation.parameters['tol1'] = 1E-6
    continuation.parameters['index1'] = -1
    continuation.parameters['index2'] = 0
    continuation.parameters['cont_max'] = options.max_steps

    continuation.parameters['h_max'] = 100

    # Initial regular point.
    u0 = np.zeros(continuation_model['n'] + continuation_model['p'])
    u0[-1] = 0.1
    H0 = continuation.model['residue'](u0)
    J0 = continuation.model['jacobian'](u0)
    t0 = continuation.tangent_vector(J0)
    w0 = 1

    continuation.continue_branch(u0, t0, w0, 'Branch1')

    plotter.show()



"""Non-shallow circular arch using the Koiter-Sanders shell theory.

This is a historical ShellPy variant of the clamped-hinged circular-arch
benchmark. It uses the thinner geometry employed in the earlier nonlinear
shell studies and is retained for comparison with the Koiter-Sanders
implementation. It is related to, but does not reproduce, the FSDT6/FSDT7
model in Section 3.2 of the current seven-parameter manuscript. Use
``../clamped_hinged_circular_arch_fsdt6_jax.py`` for that manuscript discretization.

Related source DOI: 10.1016/j.ijnonlinmec.2005.06.009.
"""

from pathlib import Path
import os

import matplotlib

# Prefer Qt for the interactive animation. The environment variable is kept
# authoritative so automated/headless runs can still select the Agg backend.
if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")
import sympy as sym
import numpy as np

from shellpy.continuationpy.continuation import Continuation
from shellpy.utils.residue_jacobian_stability import shell_jacobian, shell_residue, shell_stability
from shellpy.expansions.enriched_cosine_expansion import EnrichedCosineExpansion
from shellpy import RectangularMidSurfaceDomain

from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.koiter_tensor import koiter_load_energy
from shellpy.koiter_tensor.koiter_strain_energy_large import koiter_strain_energy_large_rotations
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
    h = shell.thickness(xi1, xi2)
    U = shell.displacement_expansion(u, xi1, xi2) * h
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
    R = 1
    b = 0.1
    alpha = 35 / 2 * (np.pi / 180)
    alpha1 = -alpha
    alpha2 = np.pi + alpha
    h = 0.001

    In = b * h ** 3 / 12

    density = 1

    E = 1
    nu = 0

    n_int_x = 40
    n_int_y = 1

    load = ConcentratedForce(0, 0, -1 / (R ** 2 / (E * In)), np.pi / 2, 0)

    rectangular_domain = RectangularMidSurfaceDomain(alpha1, alpha2, -b / 2, b / 2)

    expansion_size = {"u1": (20, 1),
                      "u2": (0, 0),
                      "u3": (20, 1)}

    boundary_conditions_u1 = {"xi1": ("S", "S"),
                              "xi2": ("O", "O")}
    boundary_conditions_u2 = {"xi1": ("S", "S"),
                              "xi2": ("S", "S")}
    boundary_conditions_u3 = {"xi1": ("S", "C"),
                              "xi2": ("O", "O")}

    boundary_conditions = {"u1": boundary_conditions_u1,
                           "u2": boundary_conditions_u2,
                           "u3": boundary_conditions_u3}

    displacement_field = EnrichedCosineExpansion(expansion_size, rectangular_domain, boundary_conditions)

    R_ = sym.Matrix([-R * sym.cos(xi1_), xi2_, R * sym.sin(xi1_)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    U_ext = koiter_load_energy(shell)

    U2_int, U3_int, U4_int = koiter_strain_energy_large_rotations(shell, n_int_x, n_int_y)
    # U2_int, U3_int, U4_int = fast_koiter_strain_energy(shell, n_int_x, n_int_y)

    # Number of generalized coordinates.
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
        displacement_scale=h,
        update_interval=options.plot_every,
    )

    # Bounds for generalized coordinates and the load parameter.
    continuation_boundary = np.zeros((n + p, 2))
    continuation_boundary[:-1, 0] = -100000
    continuation_boundary[:-1, 1] = 100000
    continuation_boundary[-1, 0] = -0.2
    continuation_boundary[-1, 1] = 50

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



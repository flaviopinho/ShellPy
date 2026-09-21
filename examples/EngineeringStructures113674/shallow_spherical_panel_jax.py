"""
This example analyzes the nonlinear behavior of a doubly curved shell
(a spherical panel) under a concentrated central load.  This shell has been
previously studied by Kobayashi and Leissa (https://doi.org/10.1016/0020-7462(94)00030-E),
Amabili (https://doi.org/10.1016/j.ijnonlinmec.2004.08.007),
and Pinho et al. (DOI: 10.1016/j.engstruct.2021.113674).  This script determines
the nonlinear static response.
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

jax.config.update("jax_enable_x64", True)

from shellpy.continuationpy.continuation import Continuation
from shellpy.koiter_tensor import koiter_load_energy, fast_koiter_strain_energy
from shellpy.sanders_koiter import strain_energy_internal_force_and_tangent_matrix_jax
from shellpy.utils import shell_stability_symmetric
# Import custom modules related to shell analysis
from shellpy.displacement_expansion import simply_supported  # Defines simply supported boundary conditions
from shellpy.expansions.eigen_function_expansion import \
    EigenFunctionExpansion  # Eigenfunction expansion for displacements
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.mid_surface_domain import RectangularMidSurfaceDomain  # Defines the geometry of the mid-surface
from shellpy.tensor_derivatives import tensor_derivative  # For calculating tensor derivatives (likely for strain)
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce  # Defines a concentrated force
from shellpy.shell import Shell  # Represents the shell structure
from shellpy.thickness import ConstantThickness  # Defines constant thickness
from shellpy.midsurface_geometry import MidSurfaceGeometry, xi1_, \
    xi2_  # Defines the mid-surface geometry and coordinate system
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


# =========================================================================
# JAX ADAPTERS
# =========================================================================
def residuo1(x, jax_func, F_ext):
    u_dof = jnp.array(x[0:-1])
    p = x[-1]
    _, F_int_jax, _ = jax_func(u_dof)
    F_int_np = np.array(F_int_jax)
    return F_int_np + F_ext * p


def jacobian1(x, jax_func, F_ext):
    u_dof = jnp.array(x[0:-1])
    _, _, K_tan_jax = jax_func(u_dof)
    J_int = np.array(K_tan_jax)
    return np.hstack((J_int, F_ext[:, np.newaxis]))


def residual_and_jacobian1(x, jax_func, F_ext):
    """Return residual and Jacobian from one energy/force/tangent call."""
    _, internal_force, tangent = jax_func(jnp.asarray(x[:-1]))
    residue = np.asarray(internal_force) + F_ext * x[-1]
    return residue, np.column_stack((np.asarray(tangent), F_ext))


def shallow_spherical_panel_output_results(shell, xi1, xi2, x, *args):
    """
    Return the load and normalized transverse displacement used in the plot.

    Args:
        shell: The Shell object.
        xi1: Array of xi1 coordinates for evaluation.
        xi2: Array of xi2 coordinates for evaluation.
        x: Vector of unknowns (displacement coefficients and load parameter).
        *args: Additional arguments (not used here).

    Returns:
        p: The load parameter.
        U[2]: The transverse displacement at the center (a/4, b/4).
        "F": String indicating the force type (likely "F" for force).
        "u_3(a/4,b/4)": String representing the transverse displacement at the center.
    """
    u = x[:-1]  # Extract displacement coefficients.
    p = x[-1]  # Extract the load parameter.

    # Calculate the displacement field (U) using the displacement expansion.
    U = shell.displacement_expansion(u, xi1, xi2)

    # Get the reciprocal base vectors (N1, N2, N3) from the mid-surface geometry.
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)

    # Combine the displacement components with the reciprocal base vectors to get the
    # displacement vector U.
    U = U[0] * N1 + U[1] * N2 + U[2] * N3

    return p, U[2] / shell.thickness(), "F", "u_3(a/4,b/4)/h"  # Return load parameter, center displacement, and labels.


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--plot-update-interval", type=int, default=1)
    options = parser.parse_args()
    print(f"Matplotlib backend: {matplotlib.get_backend()}")

    # Define shell parameters
    R = 1  # Radius of curvature
    a = 0.1  # Length in the x-direction
    b = 0.1  # Length in the y-direction
    h = 0.001  # Shell thickness
    density = 7850  # Material density

    # Material properties
    E = 206E9  # Young's modulus
    nu = 0.3  # Poisson's ratio

    # Define external concentrated force at the center of the shell
    load = ConcentratedForce(0, 0, -1, a / 2, b / 2)

    # Define the rectangular domain representing the mid-surface of the shell
    rectangular_domain = RectangularMidSurfaceDomain(0, a, 0, b)

    # Define the expansion size for displacement fields
    expansion_size = {"u1": (3, 3),  # Number of modes for in-plane displacement u1
                      "u2": (3, 3),  # Number of modes for in-plane displacement u2
                      "u3": (2, 2)}  # Number of modes for transverse displacement u3

    # Set boundary conditions (simply supported case)
    boundary_conditions = simply_supported

    # Define mode mappings for the displacement field expansion
    mapping = []
    modes_xi1 = [2 + 2, 3 + 2, 6 + 2, 7 + 2, 10 + 2, 11 + 2]
    modes_xi2 = [1, 3, 5, 7, 9, 11]
    for i in range(expansion_size["u1"][0]):
        for j in range(expansion_size["u1"][1]):
            mapping.append(("u1", modes_xi1[i], modes_xi2[j]))

    modes_xi1 = [1, 3, 5, 7, 9, 11]
    modes_xi2 = [2 + 2, 3 + 2, 6 + 2, 7 + 2, 10 + 2, 11 + 2]
    for i in range(expansion_size["u2"][0]):
        for j in range(expansion_size["u2"][1]):
            mapping.append(("u2", modes_xi1[i], modes_xi2[j]))

    modes_xi1 = [1, 3, 5, 7, 9, 11]
    modes_xi2 = [1, 3, 5, 7, 9, 11]
    for i in range(expansion_size["u3"][0]):
        for j in range(expansion_size["u3"][1]):
            mapping.append(("u3", modes_xi1[i], modes_xi2[j]))

    # Define the displacement field expansion using eigenfunctions
    displacement_field = EigenFunctionExpansion(expansion_size, rectangular_domain, boundary_conditions, mapping)

    # Define the shell geometry using a shallow shell approximation
    R_ = sym.Matrix([xi1_, xi2_, sym.sqrt(R ** 2 - (xi1_ - a / 2) ** 2 - (xi2_ - b / 2) ** 2)])
    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(h)
    material = IsotropicHomogeneousLinearElasticMaterial(E, nu, density)

    # Define the shell structure
    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    # Number of degrees of freedom
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    # Compute external and internal strain energy using Koiter's method
    U_ext = koiter_load_energy(shell)
    F_ext = tensor_derivative(U_ext, 0)

    get_U_F_and_J_jax = strain_energy_internal_force_and_tangent_matrix_jax(shell)

    # Number of variables (degrees of freedom)
    n = displacement_field.number_of_degrees_of_freedom()
    # Number of parameters (external loading factor)
    p = 1

    _, _, _ = get_U_F_and_J_jax(jnp.zeros(n_dof))

    residue = lambda u, *args: residuo1(u, get_U_F_and_J_jax, F_ext)
    jacobian = lambda u, *args: jacobian1(u, get_U_F_and_J_jax, F_ext)
    stability = shell_stability_symmetric
    reference = ReferenceCurve.from_file(
        Path(__file__).with_name("shallow_sphere_abaqus.txt"), delimiter=";",
        x_scale=-1, y_scale=1 / 0.001, label="Abaqus",
    )
    plotter = NonlinearAnalysisPlotter(
        "F", "u_3(a/4,b/4)/h", reference=reference, shell=shell,
        displacement_scale=shell.thickness(), grid_shape=(30, 30),
        update_interval=options.plot_update_interval,
    )
    output = lambda u, *args: shallow_spherical_panel_output_results(
        shell, a / 2, b / 2, u, *args)

    # Define boundaries for continuation process
    boundary_continuation = np.zeros((n + p, 2))
    boundary_continuation[:-1, 0] = -1000  # Lower bound for variables
    boundary_continuation[:-1, 1] = 1000  # Upper bound for variables
    boundary_continuation[-1, 0] = -700  # Lower bound for parameter
    boundary_continuation[-1, 1] = 700  # Upper bound for parameter

    # Define the continuation model
    modelo = {'n': n_dof,
              'p': 1,
              'residue': residue,
              'jacobian': jacobian,
              'evaluate': lambda state, *unused: residual_and_jacobian1(
                  state, get_U_F_and_J_jax, F_ext),
              'stability_check': stability,
              'boundary': boundary_continuation,
              'output_function': output,
              'plotter': plotter}

    # Initialize the continuation process
    continuation = Continuation(modelo)
    continuation.parameters['tol2'] = 0  # Tolerance for convergence
    continuation.parameters['tol1'] = 1E-3  # Step size tolerance
    continuation.parameters['index1'] = -1  # Primary parameter index
    continuation.parameters['index2'] = mapping.index(('u3', 1, 1))  # Index for tracking
    continuation.parameters['h_max'] = 10  # Maximum step size
    continuation.parameters['cont_max'] = options.max_steps

    # Define an initial regular point for the continuation process
    u0 = np.zeros(modelo['n'] + modelo['p'])
    u0[-1] = 0.1  # Initial value for the continuation parameter
    H0, J0 = continuation.evaluate(u0)
    t0 = continuation.tangent_vector(J0)  # Compute initial tangent vector
    w0 = 1  # Step direction

    # Perform continuation process
    continuation.continue_branch(u0, t0, w0, 'Branch1')

    # Show the final plot
    plotter.show()

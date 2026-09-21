import numpy as np

from .shell import Shell
from .materials.shell_density import shell_density
from .numeric_integration.gauss_integral import gauss_weights_simple_integral
from .numeric_integration.integral_weights import double_integral_weights


def first_order_kinetic_energy(shell: Shell, n_x=20, n_y=20, n_z=10,
                               integral_method=gauss_weights_simple_integral, director_components=3):
    """Return A such that kinetic energy is qdot.T @ A @ qdot.

    The displacement through the thickness is u + xi3*v. FSDT5 uses two
    director components and FSDT6/7 use three. A need not be symmetric:
    the mass matrix is A + A.T, including displacement/director coupling.
    """

    # Get integration points and weights for the double integral over the mid-surface domain
    xi1, xi2, Wxy = double_integral_weights(shell.mid_surface_domain, n_x, n_y, integral_method)

    h = shell.thickness(xi1, xi2)

    xi3, Wz = integral_method((-h / 2, h / 2), n_z)

    # Shape of xi1 (discretized domain in terms of xi1 and xi2)
    n_xy = np.shape(xi1)

    # Number of degrees of freedom (dof) for the displacement expansion
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    # Compute the contravariant metric tensor components and sqrt(G) for the shell geometry
    metric_tensor_contravariant_components = shell.mid_surface_geometry.metric_tensor_contravariant_components_extended(
        xi1, xi2)

    sqrtG = shell.mid_surface_geometry.sqrtG(xi1, xi2)

    det_shifter_tensor = shell.mid_surface_geometry.determinant_shifter_tensor(xi1, xi2, xi3)

    Wxy1 = sqrtG * Wxy

    # Integrate the zeroth, first and second density moments through thickness.
    rho = shell_density(shell.material, xi1, xi2, xi3)

    W0 = 1 / 2 * np.einsum('xyz, xy->xy', rho * xi3 ** 0 * det_shifter_tensor * Wz, Wxy1)
    W1 = 1 / 2 * np.einsum('xyz, xy->xy', rho * xi3 ** 1 * det_shifter_tensor * Wz, Wxy1)
    W2 = 1 / 2 * np.einsum('xyz, xy->xy', rho * xi3 ** 2 * det_shifter_tensor * Wz, Wxy1)

    # Covariant translational and director shape-function components.
    u = np.zeros((n_dof, 3) + n_xy)
    v = np.zeros((n_dof, 3) + n_xy)

    for i in range(n_dof):
        U = shell.displacement_expansion.shape_function(i, xi1, xi2)
        u[i] = U[0:3]
        v[i, :director_components] = U[3:3 + director_components]

    # First term: Contribution from displacement fields only
    kinetic_energy_tensor = np.einsum('ijxy, aixy, bjxy, xy->ab',
                                      metric_tensor_contravariant_components,
                                      u, u, W0, optimize=True)

    # Second term: Contribution from coupling between displacement fields and director velocities
    kinetic_energy_tensor += 2 * np.einsum('ijxy, aixy, bjxy, xy->ab',
                                           metric_tensor_contravariant_components,
                                           u, v, W1, optimize=True)

    # Third term: Contribution from director velocities only
    kinetic_energy_tensor += np.einsum('ijxy, aixy, bjxy, xy->ab',
                                       metric_tensor_contravariant_components,
                                       v, v, W2, optimize=True)

    return kinetic_energy_tensor

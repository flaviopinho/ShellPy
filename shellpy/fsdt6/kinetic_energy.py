"""FSDT6 inertia assembled from the shared first-order velocity field."""
from .._kinetic_energy import first_order_kinetic_energy
from ..numeric_integration.gauss_integral import gauss_weights_simple_integral


def kinetic_energy(shell, n_x=20, n_y=20, n_z=10, integral_method=gauss_weights_simple_integral):
    """Return A in T = qdot.T @ A @ qdot.

    Integration arguments and the historical import path are preserved.
    """
    energy = first_order_kinetic_energy(shell, n_x, n_y, n_z, integral_method,
                                       director_components=3)
    return energy

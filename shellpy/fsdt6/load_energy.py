import numpy as np
from functools import partial
from multipledispatch import dispatch as _dispatch

# Overloads belong to this module, not to a process-wide name registry.
dispatch = partial(_dispatch, namespace={})

from ..numeric_integration.boole_integral import boole_weights_simple_integral
from ..numeric_integration.default_integral_division import n_integral_default_x, n_integral_default_z, \
    n_integral_default_y
from ..numeric_integration.integral_weights import double_integral_weights
from ..shell import Shell
from ..shell_loads import ConcentratedForce, PressureLoad
from ..shell_loads.shell_conservative_load import SelfWeight


# Function to compute the energy functional for the applied loads on the shell using Koiter's theory
def load_energy(shell: Shell,
                       n_x=n_integral_default_x,
                       n_y=n_integral_default_y,
                       n_z=n_integral_default_z,
                       integral_method=boole_weights_simple_integral):
    # Get the number of degrees of freedom (DOF) for the displacement expansion
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()

    # Initialize an array to store the energy functional for each DOF
    energy_functional = np.zeros(n_dof)

    # Loop through all DOFs to calculate the energy functional for each one
    for i in range(n_dof):
        energy_functional[i] = load_energy_density(i, shell.load, shell, n_x, n_y, n_z, integral_method)

    return energy_functional


# Function to calculate the load energy density for a concentrated force load
@dispatch(int, ConcentratedForce, Shell, object, object, object, object)
def load_energy_density(i: int, load, shell, n_x, n_y, n_z, integral_method):
    # Get the position where the concentrated force is applied
    position = load.position

    # Get the displacement shape function for the given DOF and position
    U = shell.displacement_expansion.shape_function(i, position[0], position[1])
    u = U[0:3]

    # Compute the reciprocal base vectors at the given position on the shell's mid-surface
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(position[0], position[1])

    # Compute the displacement field by combining the shape functions and the reciprocal base vectors
    U = u[0] * N1 + u[1] * N2 + u[2] * N3

    # Calculate the load energy density as the negative dot product of the load vector and the displacement field
    return -np.dot(np.ravel(load.load_vector), (np.ravel(U)))


@dispatch(int, PressureLoad, Shell, object, object, object, object)
def load_energy_density(i: int, load, shell, n_x, n_y, n_z, integral_method):
    """Integrate a conservative pressure acting in the local normal direction."""
    xi1, xi2, Wxy = double_integral_weights(
        shell.mid_surface_domain, n_x, n_y, integral_method
    )
    area_weights = shell.mid_surface_geometry.sqrtG(xi1, xi2) * Wxy
    displacement = shell.displacement_expansion.shape_function(i, xi1, xi2)
    return -np.sum(load.pressure * displacement[2] * area_weights)


@dispatch(int, SelfWeight, Shell, object, object, object, object)
def load_energy_density(i: int, load, shell, n_x, n_y, n_z, integral_method):
    """
    Computes energy for self-weight (Gravity).
    """
    # 1. Obter pontos de Gauss e pesos de integração
    xi1, xi2, Wxy = double_integral_weights(shell.mid_surface_domain, n_x, n_y, integral_method)

    # 2. Jacobiano para converter área paramétrica em área real
    sqrtG = shell.mid_surface_geometry.sqrtG(xi1, xi2)
    Wxy_area = sqrtG * Wxy

    # 3. Funções de forma dos deslocamentos nos pontos de Gauss
    U_contra = shell.displacement_expansion.shape_function(i, xi1, xi2)

    # 4. Obter a espessura da casca nos pontos

    h = shell.thickness(xi1, xi2)

    # Magnitude da força por área (gamma * h)
    q_mag = load.gamma * h

    # Se for Global (Gravidade típica), projeta o deslocamento local no global
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)

    dot_product = np.zeros_like(Wxy_area)
    for j in range(3):  # Percorre as coordenadas X, Y, Z globais
        # Deslocamento global na direção j: U_g = u1*N1 + u2*N2 + u3*N3
        U_global_j = U_contra[0] * N1[j] + U_contra[1] * N2[j] + U_contra[2] * N3[j]
        dot_product += load.direction[j] * U_global_j

    # Retorna a soma do Funcional de Energia de Carga: - Integral ( q . U ) dA
    return -np.sum(q_mag * dot_product * Wxy_area)

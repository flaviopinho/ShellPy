"""Full 3D elasticity shared by FSDT6 and FSDT7/EAS.

Voigt order: (11, 22, 33, 23, 13, 12), with engineering shear strains.
The returned stiffness has matrix axes first, followed by evaluation points.
Laminated stiffness is rotated into the shell-aligned local material frame.
"""
import numpy as np
from functools import partial
from multipledispatch import dispatch as _dispatch

# Overloads belong to this module, not to a process-wide name registry.
dispatch = partial(_dispatch, namespace={})

from ..midsurface_geometry import MidSurfaceGeometry
from ..cache_decorator import cache_function
from .functionally_graded_material import FunctionallyGradedMaterial
from .isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from .laminate_orthotropic_material import LaminateOrthotropicMaterial
from .elasticity import invert_matrix_axes, orthotropic_stiffness_matrix


@dispatch(MidSurfaceGeometry, IsotropicHomogeneousLinearElasticMaterial, object)
@cache_function
def constitutive_matrix_in_material_frame(mid_surface_geometry, material, position=None):
    # Assemble compliance first, then invert the matrix axes.
    E = material.E
    nu = material.nu

    G = E / (2 * (1 + nu))

    C = np.zeros((6, 6))

    C[0, 0] = (1 / E)
    C[0, 1] = -nu / E
    C[0, 2] = -nu / E

    C[1, 0] = -nu / E
    C[1, 1] = 1 / E
    C[1, 2] = -nu / E

    C[2, 0] = -nu / E
    C[2, 1] = -nu / E
    C[2, 2] = 1 / E

    C[3, 3] = 1 / G
    C[4, 4] = 1 / G
    C[5, 5] = 1 / G

    C = np.linalg.inv(C)

    return C


@dispatch(MidSurfaceGeometry, FunctionallyGradedMaterial, object)
@cache_function
def constitutive_matrix_in_material_frame(mid_surface_geometry: MidSurfaceGeometry,
                                          material: FunctionallyGradedMaterial, position):
    # Assemble compliance first, then invert the matrix axes.

    xi1 = position[0]
    xi2 = position[1]
    xi3 = position[2]

    E = material.E(xi3)
    nu = material.nu(xi3)
    G = E / (2 * (1 + nu))
    C = np.zeros((6, 6) + E.shape)

    C[0, 0] = (1 / E)
    C[0, 1] = -nu / E
    C[0, 2] = -nu / E

    C[1, 0] = -nu / E
    C[1, 1] = 1 / E
    C[1, 2] = -nu / E

    C[2, 0] = -nu / E
    C[2, 1] = -nu / E
    C[2, 2] = 1 / E

    C[3, 3] = 1 / G
    C[4, 4] = 1 / G
    C[5, 5] = 1 / G

    return invert_matrix_axes(C)


@dispatch(MidSurfaceGeometry, LaminateOrthotropicMaterial, object)
@cache_function
def constitutive_matrix_in_material_frame(mid_surface_geometry: MidSurfaceGeometry,
                                          material: LaminateOrthotropicMaterial, position):
    # Assemble compliance first, then invert the matrix axes.

    xi1 = position[0]
    xi2 = position[1]
    xi3 = position[2]

    # Obtém o índice da lâmina correspondente a cada ponto
    index = material.lamina_index(xi1, xi2, xi3)  # shape = xi3 broadcastado

    # Shape final do array de saída
    shape_out = (6, 6) + np.shape(index)
    C_all = np.zeros(shape_out, dtype=float)

    # Monta as matrizes C para cada lâmina
    C_laminas = []
    for lamina in material.laminas:
        C = orthotropic_stiffness_matrix(lamina)

        from ..fsdt6.transformation_matrix import transformation_matrix_rotation

        T = transformation_matrix_rotation(lamina.angle)

        C_rot = np.einsum('ji,jk,kl->il', T, C, T)

        C_laminas.append(C_rot)

    C_laminas = np.array(C_laminas)  # shape = (n_laminas, 6, 6)

    # Preenche C_all usando os índices de cada ponto
    for i_lam, C in enumerate(C_laminas):
        mask = (index == i_lam)
        if np.any(mask):
            # Broadcasting para todos os pontos que pertencem à lâmina
            C_all[:, :, mask] = C[:, :, np.newaxis]

    return C_all



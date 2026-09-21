"""Small constitutive building blocks shared by material models."""
import numpy as np


def invert_matrix_axes(compliance):
    """Invert the leading 6x6 axes at every trailing evaluation point."""
    matrix_last = np.moveaxis(compliance, (0, 1), (-2, -1))
    return np.moveaxis(np.linalg.inv(matrix_last), (-2, -1), (0, 1))


def orthotropic_stiffness_matrix(material):
    """Return 3D orthotropic stiffness in engineering-strain Voigt form.

    The material must provide E_11, E_22, E_33, the three major Poisson
    ratios, and G_12, G_13, G_23. Reciprocity defines the minor ratios.
    """
    E1, E2, E3 = material.E_11, material.E_22, material.E_33
    nu12, nu13, nu23 = material.nu_12, material.nu_13, material.nu_23
    nu21 = nu12 * E2 / E1
    nu31 = nu13 * E3 / E1
    nu32 = nu23 * E3 / E2

    compliance = np.zeros((6, 6), dtype=float)
    compliance[0, 0], compliance[1, 1], compliance[2, 2] = 1 / E1, 1 / E2, 1 / E3
    compliance[0, 1], compliance[1, 0] = -nu21 / E2, -nu12 / E1
    compliance[0, 2], compliance[2, 0] = -nu31 / E3, -nu13 / E1
    compliance[1, 2], compliance[2, 1] = -nu32 / E3, -nu23 / E2
    compliance[3, 3] = 1 / material.G_23
    compliance[4, 4] = 1 / material.G_13
    compliance[5, 5] = 1 / material.G_12
    return np.linalg.inv(compliance)

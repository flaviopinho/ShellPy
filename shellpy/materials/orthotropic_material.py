import numpy as np
from .elasticity import orthotropic_stiffness_matrix


class OrthotropicMaterial:
    def __init__(self, E_11, E_22, E_33, nu_12, nu_13, nu_23, G_12, G_13, G_23, density, material_base=None):
        self.E_11 = E_11
        self.E_22 = E_22
        self.E_33 = E_33

        self.nu_12 = nu_12
        self.nu_13 = nu_13
        self.nu_23 = nu_23

        self.G_12 = G_12
        self.G_13 = G_13
        self.G_23 = G_23

        self.density = density
        if material_base is None:
            e1_material = np.array((1, 0, 0))
            e2_material = np.array((0, 1, 0))
            e3_material = np.array((0, 0, 1))
            self.material_base = np.stack((e1_material, e2_material, e3_material), axis=0)
        else:
            self.material_base = material_base

    def orthotropic_voigt_matrix(self):
        """
        Retorna a matriz constitutiva ortotrópica (6x6) para cada ponto xi3.
        Output: ndarray com shape (6,6) + xi3.shape
        """

        return orthotropic_stiffness_matrix(self)

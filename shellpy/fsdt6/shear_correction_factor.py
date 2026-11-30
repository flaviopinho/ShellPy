import numpy as np


def shear_correction_factor(C_local, xi3, Wz, det_shifter_tensor):

    C0 = np.einsum('ijxyz, xyz->ijxy', C_local, xi3 ** 0 * Wz)
    C1 = np.einsum('ijxyz, xyz->ijxy', C_local, xi3 ** 1 * Wz)
    C2 = np.einsum('ijxyz, xyz->ijxy', C_local, xi3 ** 2 * Wz)

    shape_xy = np.shape(C0)[2:]

    M = np.zeros((12, 12) + shape_xy)
    M[0:6, 0:6] = C0
    M[0:6, 6:12] = C1

    M[6:12, 0:6] = C1
    M[6:12, 6:12] = C2

    M_swapped = np.moveaxis(M, source=(0, 1), destination=(2, 3))
    H_swapped = np.linalg.inv(M_swapped)
    H = np.moveaxis(H_swapped, source=(0, 1), destination=(2, 3))

    # Local transverse shear block in Voigt order (yz, xz).
    Cs = C_local[3:5, 3:5]
    C44, C45, C55 = Cs[0, 0], Cs[0, 1], Cs[1, 1]
    det_shear = C44 * C55 - C45 ** 2
    volume_weights = Wz * det_shifter_tensor

    def stress_profile(row, moment_column):
        # Integrate the in-plane stress gradient from the lower face.
        membrane = np.einsum('jxyz,jxy->xyz', C_local[row], H[:6, moment_column])
        bending = np.einsum('jxyz,jxy->xyz', C_local[row], H[6:, moment_column])
        increment = (membrane + xi3 * bending) * Wz
        return -(np.cumsum(increment, axis=-1) - 0.5 * increment)

    def shear_energy(tau_yz, tau_xz):
        # Twice the complementary energy density: tau.T @ inv(Cs) @ tau.
        twice_density = (C55 * tau_yz ** 2 - 2 * C45 * tau_yz * tau_xz
                         + C44 * tau_xz ** 2) / det_shear
        return 0.5 * np.einsum('xyz,xyz->xy', twice_density, volume_weights)

    # Unit Qx: gradients of sigma_xy and sigma_xx under Mxx.
    Ux = shear_energy(stress_profile(5, 6), stress_profile(0, 6))
    # Unit Qy: gradients of sigma_yy and sigma_xy under Myy.
    Uy = shear_energy(stress_profile(1, 7), stress_profile(5, 7))

    Cs_integral = np.einsum('abxyz,xyz->abxy', Cs, volume_weights)

    Delta = Cs_integral[0, 0] * Cs_integral[1, 1] - Cs_integral[0, 1] ** 2

    k1 = 0.5 * Cs_integral[0, 0] / Ux / Delta
    k2 = 0.5 * Cs_integral[1, 1] / Uy / Delta
    k3 = np.sqrt(k1*k2)

    return k1, k2, k3

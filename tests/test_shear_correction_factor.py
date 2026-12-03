import numpy as np
import pytest

from shellpy.fsdt6.shear_correction_factor import shear_correction_factor
from shellpy.fsdt6.transformation_matrix import transformation_matrix_rotation


@pytest.mark.parametrize("angles, expected", [
    ([0, 90, 90, 0], [0.5953, 0.7202]),
    ([30, -30], [0.8776, 0.7636]),
    ([30, -30, -30, 30], [0.6761, 0.7232]),
])
def test_shear_stiffness_multipliers_lee_table_1(angles, expected):
    # Lee et al., Composite Structures 377, 119851, Eq. (15).
    # Embed the reduced plate stiffness with a decoupled normal component.
    compliance = np.diag([1 / 25, 1., 1., 5., 2., 2.])
    compliance[0, 1] = compliance[1, 0] = -0.25 / 25
    ply_stiffness = np.linalg.inv(compliance)
    subintervals_per_ply = 64
    n = subintervals_per_ply * len(angles)
    points, weights = np.polynomial.legendre.leggauss(4)
    z = ((np.arange(n)[:, None] + (1 + points) / 2) / n - 0.5).reshape(1, 1, -1)
    wz = np.tile(weights / (2 * n), n).reshape(z.shape)
    layers = []
    for angle in angles:
        rotation = transformation_matrix_rotation(np.deg2rad(angle))
        layers.append(rotation.T @ ply_stiffness @ rotation)
    stiffness = np.repeat(np.stack(layers, axis=-1), 4 * subintervals_per_ply, axis=-1)
    k1, k2, k3 = shear_correction_factor(
        stiffness[:, :, None, None, :], z, wz, np.ones_like(z)
    )
    np.testing.assert_allclose([k1.item(), k2.item()], expected, atol=0.0001, rtol=0)
    np.testing.assert_allclose(k3 ** 2, k1 * k2)

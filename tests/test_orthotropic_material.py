"""Regression tests for user-supplied orthotropic elastic constants."""
import numpy as np

from shellpy.materials.orthotropic_material import OrthotropicMaterial


def test_supplied_shear_moduli_are_preserved():
    material = OrthotropicMaterial(100, 50, 25, .2, .1, .15, 7, 8, 9, 1)
    compliance = np.linalg.inv(material.orthotropic_voigt_matrix())
    np.testing.assert_allclose(
        [compliance[5, 5], compliance[4, 4], compliance[3, 3]],
        [1 / 7, 1 / 8, 1 / 9],
        rtol=1e-13,
    )
    np.testing.assert_allclose(compliance, compliance.T, rtol=1e-13, atol=1e-15)

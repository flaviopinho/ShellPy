"""Constitutive laws must remain independent when theories coexist."""
import numpy as np
import sympy as sym

from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.materials import IsotropicHomogeneousLinearElasticMaterial
from shellpy.fsdt5.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame as fsdt5
from shellpy.fsdt6.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame as fsdt6
from shellpy.fsdt7_eas.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame as fsdt7
from shellpy.materials.functionally_graded_material import FunctionallyGradedMaterial


def test_theories_do_not_overwrite_each_other():
    geometry = MidSurfaceGeometry(sym.Matrix([xi1_, xi2_, 0]))
    material = IsotropicHomogeneousLinearElasticMaterial(10, 0.3, 1)
    # FSDT5 retains its existing unit thickness-normal entry; FSDT6/7 use 3D elasticity.
    assert fsdt5(geometry, material, None)[2, 2] == 1
    expected = 10 * (1 - 0.3) / ((1 + 0.3) * (1 - 2 * 0.3))
    for law in (fsdt6, fsdt7):
        np.testing.assert_allclose(law(geometry, material, None)[2, 2], expected)
    assert fsdt5(geometry, material, None)[2, 2] == 1


def test_graded_material_constant_limit_and_material_changes():
    geometry = MidSurfaceGeometry(sym.Matrix([xi1_, xi2_, 0]))
    z = np.array([-0.02, 0, 0.02])
    graded = FunctionallyGradedMaterial(10, 10, .3, .3, 1, 1, lambda z: z * 0)
    for modulus in (10, 20):
        homogeneous = IsotropicHomogeneousLinearElasticMaterial(modulus, .3, 1)
        graded.E_0 = graded.E_1 = modulus
        for law in (fsdt6, fsdt7):
            expected = np.repeat(law(geometry, homogeneous, None)[:, :, None], len(z), axis=2)
            np.testing.assert_allclose(law(geometry, graded, (0, 0, z)), expected, rtol=1e-13)

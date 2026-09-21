"""Exact thickness moments on a flat shell with nonorthogonal coordinates."""
import numpy as np
import pytest
import sympy as sym

from shellpy import Shell, ConstantThickness, MidSurfaceGeometry, RectangularMidSurfaceDomain, xi1_, xi2_
from shellpy.materials.functionally_graded_material import FunctionallyGradedMaterial
from shellpy.fsdt5.kinetic_energy import kinetic_energy as kinetic5
from shellpy.fsdt6.kinetic_energy import kinetic_energy as kinetic6
from shellpy.fsdt7_eas.mass_matrix import mass_matrix


class ConstantComponents:
    """One constant generalized velocity per covariant component."""
    def __init__(self, fields):
        self.fields = fields

    def number_of_degrees_of_freedom(self):
        return self.fields

    def shape_function(self, i, x, y):
        values = np.zeros((self.fields,) + np.shape(x))
        values[i] = 1
        return values


@pytest.mark.parametrize("slope", [0, 3])
@pytest.mark.parametrize("fields", [5, 6])
def test_inertia_matches_exact_density_moments(slope, fields):
    a, b, h = 2., 3., .2
    geometry = MidSurfaceGeometry(sym.Matrix([xi1_ + sym.Rational(1, 5)*xi2_, xi2_, 0]))
    material = FunctionallyGradedMaterial(10, 10, .3, .3, 2 + slope, 2, lambda z: z)
    shell = Shell(geometry, ConstantThickness(h), RectangularMidSurfaceDomain(0, a, 0, b),
                  material, ConstantComponents(fields), None)
    # sqrt(det(g)) = 1 and rho(z) = 2 + slope*z.
    metric_inverse = np.array([[1.04, -.2, 0], [-.2, 1, 0], [0, 0, 1]])
    moments = a*b*np.array([2*h, slope*h**3/12, 2*h**3/12])
    director = fields - 3
    expected = np.block([
        [moments[0]*metric_inverse, moments[1]*metric_inverse[:, :director]],
        [moments[1]*metric_inverse[:director, :], moments[2]*metric_inverse[:director, :director]],
    ])
    energy = (kinetic5 if fields == 5 else kinetic6)(shell, 2, 2, 3)
    np.testing.assert_allclose(energy + energy.T, expected, rtol=1e-13, atol=1e-14)
    velocity = np.arange(1., fields + 1)
    np.testing.assert_allclose(velocity @ energy @ velocity, .5*velocity @ expected @ velocity)
    assert np.linalg.eigvalsh(expected).min() > 0
    if fields == 6:
        np.testing.assert_allclose(mass_matrix(shell, 2, 2, 3), expected, rtol=1e-13, atol=1e-14)

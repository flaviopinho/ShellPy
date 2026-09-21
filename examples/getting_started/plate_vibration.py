"""First bending frequency of a simply supported thin square plate.

Run from the repository root after installing ShellPy:
    python -m examples.getting_started.plate_vibration

One sine product is exact for this uniform flat-plate bending mode. SI units
are used throughout. This analytical check is not a reproduction of a paper.
"""
import numpy as np
import sympy as sym

from shellpy import Shell, ConstantThickness, RectangularMidSurfaceDomain, MidSurfaceGeometry, xi1_, xi2_
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy.koiter_tensor import fast_koiter_kinetic_energy, fast_koiter_quadratic_strain_energy
from shellpy.materials import IsotropicHomogeneousLinearElasticMaterial


def first_bending_frequency():
    """Return the Ritz frequency and the analytical frequency, both in Hz."""
    a, b, h = 1., 1., .001
    young, poisson, density = 70e9, .3, 2700.
    domain = RectangularMidSurfaceDomain(0, a, 0, b)
    sizes = {"u1": (0, 0), "u2": (0, 0), "u3": (1, 1)}
    conditions = {field: {"xi1": ("S", "S"), "xi2": ("S", "S")} for field in sizes}
    expansion = EigenFunctionExpansion(sizes, domain, conditions)
    shell = Shell(MidSurfaceGeometry(sym.Matrix([xi1_, xi2_, 0])), ConstantThickness(h),
                  domain, IsotropicHomogeneousLinearElasticMaterial(young, poisson, density),
                  expansion, None)
    # Both routines return quadratic energy coefficients; their common factor
    # of 1/2 cancels in the one-DOF stiffness-to-mass ratio.
    kinetic = fast_koiter_kinetic_energy(shell, 12, 12)
    elastic = fast_koiter_quadratic_strain_energy(shell, 12, 12)
    frequency = np.sqrt(elastic[0, 0] / kinetic[0, 0]) / (2 * np.pi)
    bending_stiffness = young*h**3 / (12*(1 - poisson**2))
    analytical = np.pi/2 * np.sqrt(bending_stiffness/(density*h)) * (1/a**2 + 1/b**2)
    return float(frequency), float(analytical)


if __name__ == "__main__":
    numerical, exact = first_bending_frequency()
    print(f"Ritz: {numerical:.8f} Hz; analytical: {exact:.8f} Hz")

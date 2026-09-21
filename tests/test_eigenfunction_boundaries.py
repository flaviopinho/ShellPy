"""Checks for the currently implemented free-free basis."""

import numpy as np

from shellpy.expansions.determine_eigen_functions import free_free


def test_free_free_derivatives_match_the_trigonometric_definition():
    """Keep the implemented derivative phase convention stable.

    This is an algebraic regression check. It does not assert the natural
    free-edge conditions; those are documented as a pending scientific change
    in ``docs/eigenfunction-boundary-audit.md``.
    """
    functions = free_free(maximum_derivative=4, maximum_mode=2)
    x = np.array([0.17, 0.37, 0.81])

    np.testing.assert_allclose(
        functions[(2, 0)](x), np.sin(np.pi * x), rtol=0.0, atol=1.0e-14
    )
    np.testing.assert_allclose(
        functions[(2, 1)](x), np.pi * np.cos(np.pi * x),
        rtol=0.0, atol=1.0e-14,
    )
    np.testing.assert_allclose(
        functions[(2, 2)](x), -(np.pi ** 2) * np.sin(np.pi * x),
        rtol=0.0, atol=1.0e-14,
    )


def test_free_free_rigid_modes_are_constant_and_linear():
    functions = free_free(maximum_derivative=4, maximum_mode=0)
    x = np.array([0.0, 0.25, 1.0])

    np.testing.assert_allclose(functions[(0, 0)](x), 1.0)
    np.testing.assert_allclose(functions[(0, 1)](x), 0.0)
    np.testing.assert_allclose(functions[(1, 0)](x), x)
    np.testing.assert_allclose(functions[(1, 1)](x), 1.0)

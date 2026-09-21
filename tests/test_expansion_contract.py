"""Physical-coordinate derivatives and DOF ordering of both Ritz bases."""
import numpy as np
import pytest

from shellpy import RectangularMidSurfaceDomain
from shellpy.expansions.eigen_function_expansion import EigenFunctionExpansion
from shellpy.expansions.enriched_cosine_expansion import EnrichedCosineExpansion
from shellpy.expansions.polinomial_expansion import LegendreSeries, ChebyshevSeries


@pytest.fixture(params=[EigenFunctionExpansion, EnrichedCosineExpansion, LegendreSeries, ChebyshevSeries])
def expansion_type(request):
    return request.param


@pytest.mark.parametrize("fields", [3, 5, 6])
def test_mapping_and_superposition(expansion_type, fields):
    names = ("u1", "u2", "u3", "v1", "v2", "v3")[:fields]
    sizes = {name: (2, 1) for name in names}
    bc = {name: {"xi1": ("S", "S"), "xi2": ("S", "S")} for name in names}
    basis = expansion_type(sizes, RectangularMidSurfaceDomain(1, 3, -2, 1), bc)
    assert basis.number_of_degrees_of_freedom() == 2 * fields
    assert [basis.mapping(i) for i in range(2 * fields)] == [
        (name, mode, 1) for name in names for mode in (1, 2)
    ]
    x, y = np.meshgrid([1.3, 2.2], [-1.6, 0.2], indexing="ij")
    coefficients = np.arange(1, 2 * fields + 1)
    expected = sum(coefficients[i] * basis.shape_function(i, x, y)
                   for i in range(2 * fields))
    np.testing.assert_allclose(basis(coefficients, x, y), expected)


def test_derivatives_and_custom_mapping(expansion_type):
    sizes = {name: (2, 2) for name in ("u1", "u2", "u3")}
    bc = {name: {"xi1": ("S", "S"), "xi2": ("S", "S")} for name in sizes}
    mapping = [("u3", 2, 1), ("u1", 1, 2)]
    basis = expansion_type(sizes, RectangularMidSurfaceDomain(1, 3, -2, 1), bc, mapping)
    assert basis.number_of_degrees_of_freedom() == 2
    assert basis.mapping(0) == mapping[0]
    x, y, step = 1.4, -0.8, 1e-5
    for mode in range(2):
        first = basis.shape_function_first_derivatives(mode, x, y)
        second = basis.shape_function_second_derivatives(mode, x, y)
        for axis, (dx, dy) in enumerate(((step, 0), (0, step))):
            numerical_first = (basis.shape_function(mode, x + dx, y + dy)
                               - basis.shape_function(mode, x - dx, y - dy)) / (2 * step)
            numerical_second = (basis.shape_function_first_derivatives(mode, x + dx, y + dy)
                                - basis.shape_function_first_derivatives(mode, x - dx, y - dy)) / (2 * step)
            np.testing.assert_allclose(first[:, axis], numerical_first, rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(second[:, :, axis], numerical_second, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(second, second.swapaxes(1, 2), atol=1e-12)


def test_custom_mapping_accepts_sparse_mode_numbers(expansion_type):
    sizes = {name: (1, 1) for name in ("u1", "u2", "u3")}
    bc = {name: {"xi1": ("S", "S"), "xi2": ("S", "S")} for name in sizes}
    mapping = [("u1", 4, 1), ("u2", 1, 4), ("u3", 5, 5)]

    basis = expansion_type(
        sizes, RectangularMidSurfaceDomain(0, 1, 0, 1), bc, mapping
    )

    assert [basis.mapping(i) for i in range(3)] == mapping


@pytest.mark.parametrize(
    "sizes,mapping,message",
    [
        ({"bad": (1, 1), "u2": (1, 1), "u3": (1, 1)}, None, "Unknown field"),
        ({"u1": (1, -1), "u2": (1, 1), "u3": (1, 1)}, None, "non-negative"),
        ({"u1": (1, 1), "u2": (1, 1), "u3": (1, 1)}, [("u1", 0, 1)], "positive integer"),
    ],
)
def test_invalid_expansion_definition_is_rejected(expansion_type, sizes, mapping, message):
    bc = {name: {"xi1": ("S", "S"), "xi2": ("S", "S")} for name in sizes}
    with pytest.raises(ValueError, match=message):
        expansion_type(sizes, RectangularMidSurfaceDomain(0, 1, 0, 1), bc, mapping)

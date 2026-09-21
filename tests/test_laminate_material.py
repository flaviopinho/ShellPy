"""Laminate thickness convention, indexing, and density properties."""
import numpy as np
import pytest

from shellpy import ConstantThickness
from shellpy.materials.laminate_orthotropic_material import Lamina, LaminateOrthotropicMaterial


def lamina(density, thickness):
    return Lamina(10, 5, 5, .2, .2, .2, 3, 3, 2, density, 0, thickness)


def test_laminae_cover_normalized_thickness_and_average_density():
    material = LaminateOrthotropicMaterial(
        [lamina(1000, .5), lamina(2000, 1.5)], ConstantThickness(.2)
    )
    assert material._compute_average_density() == 1750
    np.testing.assert_array_equal(material.lamina_index(0, 0, np.array([-.1, -.05, .1])), [0, 1, 1])
    assert material.lamina_index(0, 0, -.1) == 0
    x, y = np.meshgrid([0., 1.], [0., 2., 3.], indexing="ij")
    np.testing.assert_array_equal(material.lamina_index(x, y, .1), np.ones_like(x, dtype=int))


def test_invalid_normalized_layup_is_rejected():
    with pytest.raises(ValueError, match="sum to 2"):
        LaminateOrthotropicMaterial([lamina(1000, 1)], ConstantThickness(.2))

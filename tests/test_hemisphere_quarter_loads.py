"""Regression tests for the quarter-hemisphere symmetry loads."""

import numpy as np
import pytest

from examples.composite_structures_submitted_paper.pinched_laminated_hemisphere_with_hole_fsdt6_jax import (
    quarter_model_point_loads as fsdt6_loads,
)
from examples.composite_structures_submitted_paper.pinched_laminated_hemisphere_with_hole_fsdt7_eas_jax import (
    quarter_model_point_loads as fsdt7_loads,
)


@pytest.mark.parametrize("load_factory", (fsdt6_loads, fsdt7_loads))
def test_each_physical_point_load_is_halved_on_the_quarter_model(load_factory):
    inward, outward = load_factory()

    np.testing.assert_allclose(inward.load_vector[:, 0], (-0.5, 0.0, 0.0))
    np.testing.assert_allclose(outward.load_vector[:, 0], (0.0, 0.5, 0.0))
    np.testing.assert_allclose(inward.position[:, 0], (np.pi / 2, 0.0))
    np.testing.assert_allclose(
        outward.position[:, 0], (np.pi / 2, np.pi / 2)
    )
    assert not inward.is_local
    assert not outward.is_local

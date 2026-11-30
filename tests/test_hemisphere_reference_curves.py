"""Regression tests for the Section 3.4 comparison data."""

import numpy as np

from examples.comstr_d_26_05228.postprocessing.pinched_hemisphere_reference_curves import (
    load_pinched_hemisphere_reference_curves,
)


def test_abaqus_hemisphere_curves_are_loaded_in_plot_coordinates():
    published, c3d20 = load_pinched_hemisphere_reference_curves()

    assert published.label == "Kreja and Schmidt (2006), LRT56 (P x 2)"
    np.testing.assert_allclose((published.x[0], published.y[0]), (0.0, 0.0))
    np.testing.assert_allclose((published.x[-1], published.y[-1]),
                               (2.0 * 158.42099, 7.0699868))
    assert c3d20.label == "Abaqus C3D20 (this work)"
    # The current supplied C3D20 export contains 101 plot points.
    assert c3d20.x.size == 101
    np.testing.assert_allclose((c3d20.x[-1], c3d20.y[-1]),
                               (899.5038033, 9.86388588))

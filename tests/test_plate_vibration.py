"""End-to-end analytical regression for the introductory example."""
import numpy as np

from examples.getting_started.plate_vibration import first_bending_frequency


def test_simply_supported_plate_frequency():
    frequency, analytical = first_bending_frequency()
    np.testing.assert_allclose(frequency, analytical, rtol=1e-6)

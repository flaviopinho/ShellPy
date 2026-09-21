"""Engineering-strain Voigt conversion shared by FSDT formulations."""
import numpy as np

from shellpy.voigt import symmetric_tensor_to_voigt


def test_tensor_to_engineering_strain_voigt_on_grid():
    tensor = np.arange(3 * 3 * 2 * 4, dtype=float).reshape(3, 3, 2, 4)
    result = symmetric_tensor_to_voigt(tensor)
    assert result.shape == (6, 2, 4)
    np.testing.assert_array_equal(result[0], tensor[0, 0])
    np.testing.assert_array_equal(result[3], tensor[1, 2] + tensor[2, 1])
    np.testing.assert_array_equal(result[4], tensor[0, 2] + tensor[2, 0])
    np.testing.assert_array_equal(result[5], tensor[0, 1] + tensor[1, 0])

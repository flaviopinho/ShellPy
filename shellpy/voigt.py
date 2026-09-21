"""Conversions to the engineering-strain Voigt convention used by ShellPy."""
import numpy as np


def symmetric_tensor_to_voigt(tensor):
    """Convert (...)-valued 3x3 strain tensors to (11,22,33,23,13,12).

    Normal components are tensor strains. Shear components are engineering
    strains, so each is the sum of the two symmetric tensor entries.
    """
    return np.stack(
        [
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            tensor[1, 2] + tensor[2, 1],
            tensor[0, 2] + tensor[2, 0],
            tensor[0, 1] + tensor[1, 0],
        ],
        axis=0,
    )

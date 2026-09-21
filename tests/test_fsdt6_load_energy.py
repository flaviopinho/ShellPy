import numpy as np

from examples.composite_structures_submitted_paper.asymmetric_cross_ply_plate_strip_fsdt6_jax import create_shell
from shellpy.fsdt6.load_energy import load_energy


def test_fsdt6_pressure_load_is_assembled_for_every_degree_of_freedom():
    shell, _ = create_shell(n_modes=1)
    generalized_load = load_energy(shell, n_x=3, n_y=3)

    assert generalized_load.shape == (6,)
    assert np.all(np.isfinite(generalized_load))
    assert np.linalg.norm(generalized_load) > 0

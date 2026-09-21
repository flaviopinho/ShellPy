import jax
import numpy as np
import pytest

from examples.composite_structures_submitted_paper.asymmetric_cross_ply_plate_strip_fsdt6_jax import create_shell
from shellpy.fsdt6.strain_energy import strain_energy
from shellpy.fsdt6_jax import fsdt6_strain_energy_internal_force_tangent_matrix_jax
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.utils.residue_jacobian_stability import shell_jacobian, shell_residue

jax.config.update("jax_enable_x64", True)
pytestmark = [pytest.mark.jax, pytest.mark.scientific]


def test_fsdt6_jax_matches_polynomial_energy_formulation():
    shell, _ = create_shell(n_modes=1)
    energy_tensors = strain_energy(shell, n_x=2, n_y=2, n_z=2)
    force_tensors = [tensor_derivative(tensor, 0) for tensor in energy_tensors]
    tangent_tensors = [tensor_derivative(tensor, 1) for tensor in force_tensors]

    force_jax, force_and_tangent_jax, tangent_product_jax = (
        fsdt6_strain_energy_internal_force_tangent_matrix_jax(
            shell, 2, 2, 2, include_jvp=True
        )
    )
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    displacement = np.linspace(-1.0e-4, 1.0e-4, n_dof)
    state = np.append(displacement, 0.0)
    zero_load = np.zeros(n_dof)

    expected_force = shell_residue(force_tensors, zero_load, state)
    expected_tangent = shell_jacobian(tangent_tensors, zero_load, state)[:, :-1]
    actual_force, actual_tangent = force_and_tangent_jax(displacement)

    np.testing.assert_allclose(actual_force, expected_force, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(actual_tangent, expected_tangent, rtol=1e-11, atol=1e-8)
    np.testing.assert_allclose(actual_tangent, np.asarray(actual_tangent).T, atol=1e-9)

    direction = np.linspace(1.0, 2.0, n_dof)
    direction /= np.linalg.norm(direction)
    step = 1.0e-6
    finite_difference = (
        np.asarray(force_jax(displacement + step * direction))
        - np.asarray(force_jax(displacement - step * direction))
    ) / (2 * step)
    np.testing.assert_allclose(actual_tangent @ direction, finite_difference,
                               rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(
        tangent_product_jax(displacement, direction), actual_tangent @ direction,
        rtol=1e-11, atol=1e-8,
    )

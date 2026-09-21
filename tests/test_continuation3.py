"""Regression tests for matrix-free Newton-Krylov continuation."""

import numpy as np
import pytest

from examples.continuation.newton_krylov_cubic import (
    dense_jacobian, jacobian_vector_product, residual,
    structural_tangent_product,
)
from shellpy.continuationpy import (
    Continuation3, Continuation3Options, KrylovOptions,
    build_jax_equilibrium_model, factorized_structural_preconditioner,
)


def cubic_model():
    return {
        "n": 1,
        "residual": residual,
        "jvp": jacobian_vector_product,
        "structural_jvp": structural_tangent_product,
        "jacobian": dense_jacobian,
        "boundary": np.array([[-2.0, 2.0], [-1.0, 1.0]]),
        "output_function": lambda state: (state[0], state[1], "x", "load"),
    }


def test_augmented_operator_matches_dense_bordered_jacobian():
    model = cubic_model()
    continuation = Continuation3(model)
    state = np.array([0.2, 0.1])
    reference = np.array([0.6, 0.8])
    direction = np.array([-0.4, 0.7])
    dense_bordered = np.vstack((dense_jacobian(state, model), reference))

    product = continuation.augmented_operator(state, reference) @ direction

    np.testing.assert_allclose(product, dense_bordered @ direction)


@pytest.mark.parametrize("method", ["gmres", "lgmres"])
def test_cubic_branch_satisfies_equilibrium_without_dense_fallback(method):
    options = Continuation3Options(
        maximum_steps=24,
        initial_step=0.04,
        minimum_step=1e-5,
        maximum_step=0.04,
        residual_tolerance=1e-9,
        correction_tolerance=1e-9,
        verbose=False,
        krylov=KrylovOptions(method=method, relative_tolerance=1e-10),
    )
    continuation = Continuation3(cubic_model(), options)

    branch = continuation.continue_branch(
        np.zeros(2), np.array([1.0, 1.0]) / np.sqrt(2.0),
        branch_name="cubic",
    )

    assert len(branch) == 24
    for point in branch:
        np.testing.assert_allclose(residual(point["u"], cubic_model()), 0.0,
                                   atol=2e-9)
        np.testing.assert_allclose(np.linalg.norm(point["t_u"]), 1.0,
                                   atol=1e-10)
    loads = np.array([point["u"][-1] for point in branch])
    turning_index = int(np.argmax(loads))
    assert 0 < turning_index < len(loads) - 1
    assert loads[-1] < loads[turning_index]
    assert continuation.statistics.dense_fallbacks == 0
    assert continuation.statistics.jacobian_vector_products > 0
    assert continuation.statistics.krylov_solves > 0


def test_jax_model_adapter_builds_full_state_products():
    stiffness = np.array([[3.0, 0.5], [0.5, 2.0]])
    external_force = np.array([-1.0, 2.0])
    internal_force = lambda coefficients: stiffness @ coefficients
    tangent_product = lambda coefficients, direction: stiffness @ direction
    model = build_jax_equilibrium_model(
        internal_force, tangent_product, external_force, regularization=0.1
    )
    state = np.array([0.2, -0.4, 1.5])
    direction = np.array([-0.3, 0.7, 0.2])

    expected_residual = (
        stiffness @ state[:-1] + external_force * state[-1] + 0.1 * state[:-1]
    )
    expected_product = (
        stiffness @ direction[:-1] + external_force * direction[-1]
        + 0.1 * direction[:-1]
    )

    np.testing.assert_allclose(model["residual"](state, model), expected_residual)
    np.testing.assert_allclose(model["jvp"](state, direction, model), expected_product)


def test_continuation3_requires_matrix_free_callbacks():
    with pytest.raises(ValueError, match="requires"):
        Continuation3({"residual": lambda state, model: state})


def test_factorized_structural_preconditioner_applies_block_inverse():
    stiffness = np.array([[4.0, 1.0], [1.0, 3.0]])
    factory = factorized_structural_preconditioner(
        stiffness, parameter_scale=2.0
    )
    operator = factory(np.zeros(3), np.ones(3), {})
    vector = np.array([2.0, -1.0, 6.0])

    result = operator @ vector

    np.testing.assert_allclose(result[:-1], np.linalg.solve(stiffness, vector[:-1]))
    np.testing.assert_allclose(result[-1], 3.0)

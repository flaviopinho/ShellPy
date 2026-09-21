"""Tests for optional, numerically conservative continuation optimizations."""

import numpy as np
import pytest

from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.utils import shell_stability, shell_stability_symmetric
from examples.EngineeringStructures113674.shallow_spherical_panel_jax import (
    jacobian1 as engineering_jacobian,
    residual_and_jacobian1 as engineering_evaluate,
    residuo1 as engineering_residual,
)
from examples.composite_structures_submitted_paper.asymmetric_cross_ply_plate_strip_fsdt6_jax import (
    jacobian as plate_jacobian,
    residual as plate_residual,
    residual_and_jacobian as plate_evaluate,
)
from examples.composite_structures_submitted_paper.pinched_laminated_hemisphere_with_hole_fsdt6_jax import (
    jacobian as hemisphere_jacobian,
    residual as hemisphere_residual,
    residual_and_jacobian as hemisphere_evaluate,
)


def test_combined_evaluation_avoids_separate_callbacks():
    calls = {"combined": 0, "residue": 0, "jacobian": 0}

    def evaluate(state, model):
        calls["combined"] += 1
        return np.array([state[0]]), np.array([[2.0, 1.0]])

    model = {
        "evaluate": evaluate,
        "residue": lambda state, model: calls.__setitem__(
            "residue", calls["residue"] + 1
        ) or np.array([state[0]]),
        "jacobian": lambda state, model: calls.__setitem__(
            "jacobian", calls["jacobian"] + 1
        ) or np.array([[2.0, 1.0]]),
    }
    continuation = Continuation2(model)

    residue, jacobian = continuation.evaluate(np.array([3.0, 0.0]))

    np.testing.assert_allclose(residue, [3.0])
    np.testing.assert_allclose(jacobian, [[2.0, 1.0]])
    assert calls == {"combined": 1, "residue": 0, "jacobian": 0}


def test_combined_evaluation_can_be_disabled():
    calls = {"combined": 0}
    model = {
        "evaluate": lambda state, model: calls.__setitem__("combined", 1),
        "residue": lambda state, model: np.array([state[0]]),
        "jacobian": lambda state, model: np.array([[2.0, 1.0]]),
    }
    continuation = Continuation2(
        model, ContinuationOptions(combined_evaluation=False)
    )

    residue, jacobian = continuation.evaluate(np.array([3.0, 0.0]))

    np.testing.assert_allclose(residue, [3.0])
    np.testing.assert_allclose(jacobian, [[2.0, 1.0]])
    assert calls["combined"] == 0


def test_bordered_tangent_matches_null_space_and_orientation():
    jacobian = np.array([[2.0, -1.0, 0.5], [0.0, 3.0, 1.0]])
    reference = np.array([0.2, 0.1, 0.97])
    reference /= np.linalg.norm(reference)
    continuation = Continuation2(
        {}, ContinuationOptions(tangent_method="bordered")
    )

    tangent = continuation.tangent_vector(jacobian, reference=reference)

    np.testing.assert_allclose(jacobian @ tangent, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(tangent), 1.0)
    assert np.dot(tangent, reference) > 0


def test_symmetric_stability_matches_general_solver():
    structural_tangent = np.array([[4.0, 1.0], [1.0, 2.0]])
    jacobian = np.column_stack((structural_tangent, np.ones(2)))
    model = {"n": 2}

    general = shell_stability(None, jacobian, model)
    symmetric = shell_stability_symmetric(None, jacobian, model)

    np.testing.assert_allclose(symmetric[0], general[0], atol=1e-12)
    assert symmetric[1] == general[1]


def test_symmetric_stability_rejects_a_nonsymmetric_tangent():
    jacobian = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0]])

    with pytest.raises(ValueError, match="requires a symmetric"):
        shell_stability_symmetric(None, jacobian, {"n": 2})


def test_plate_combined_callback_matches_separate_callbacks():
    state = np.array([0.2, -0.3, 1.5])
    force = np.array([2.0, -1.0])
    tangent = np.array([[3.0, 0.5], [0.5, 4.0]])
    external = np.array([-0.2, 0.7])
    force_only = lambda coefficients: force
    force_and_tangent = lambda coefficients: (force, tangent)

    combined = plate_evaluate(state, force_and_tangent, external)

    np.testing.assert_allclose(combined[0], plate_residual(state, force_only, external))
    np.testing.assert_allclose(
        combined[1], plate_jacobian(state, force_and_tangent, external)
    )


def test_regularized_combined_callback_matches_separate_callbacks():
    state = np.array([0.2, -0.3, 1.5])
    force = np.array([2.0, -1.0])
    tangent = np.array([[3.0, 0.5], [0.5, 4.0]])
    external = np.array([-0.2, 0.7])
    regularization = 1e-4
    force_only = lambda coefficients: force
    force_and_tangent = lambda coefficients: (force, tangent)

    combined = hemisphere_evaluate(
        state, force_and_tangent, external, regularization
    )

    np.testing.assert_allclose(
        combined[0], hemisphere_residual(
            state, force_only, external, regularization
        )
    )
    np.testing.assert_allclose(
        combined[1], hemisphere_jacobian(
            state, force_and_tangent, external, regularization
        )
    )


def test_engineering_combined_callback_matches_separate_callbacks():
    state = np.array([0.2, -0.3, 1.5])
    force = np.array([2.0, -1.0])
    tangent = np.array([[3.0, 0.5], [0.5, 4.0]])
    external = np.array([-0.2, 0.7])
    full_evaluation = lambda coefficients: (8.0, force, tangent)

    combined = engineering_evaluate(state, full_evaluation, external)

    np.testing.assert_allclose(
        combined[0], engineering_residual(state, full_evaluation, external)
    )
    np.testing.assert_allclose(
        combined[1], engineering_jacobian(state, full_evaluation, external)
    )


@pytest.mark.parametrize(
    "keyword,value",
    [("tangent_method", "invalid"), ("jacobian_update_interval", 0),
     ("stability_check_interval", 0)],
)
def test_invalid_performance_options_are_rejected(keyword, value):
    with pytest.raises(ValueError):
        ContinuationOptions(**{keyword: value})


"""Measure the main stages of the JAX nonlinear shell pipeline.

Run from the repository root.  The default sizes are intentionally small; the
article models are expensive and should be profiled in an isolated run.
"""

import argparse
import json
import time

import jax
import numpy as np
import psutil
import scipy.linalg

from examples.composite_structures_submitted_paper.asymmetric_cross_ply_plate_strip_fsdt6_jax import (
    create_shell as create_plate_fsdt6,
)
from examples.composite_structures_submitted_paper.asymmetric_cross_ply_plate_strip_fsdt7_eas_jax import (
    create_shell as create_plate_fsdt7,
)
from shellpy.fsdt6_jax import fsdt6_strain_energy_internal_force_tangent_matrix_jax
from shellpy.fsdt7_eas_jax import fsdt7_strain_energy_internal_force_tangent_matrix_jax


def elapsed(function):
    start = time.perf_counter()
    value = function()
    jax.tree.map(
        lambda item: item.block_until_ready() if hasattr(item, "block_until_ready") else item,
        value,
    )
    return time.perf_counter() - start, value


def profile_theory(theory, modes, integration):
    process = psutil.Process()
    rss_start = process.memory_info().rss
    if theory == "fsdt6":
        setup_time, (shell, _) = elapsed(lambda: create_plate_fsdt6(modes))
        factory = lambda: fsdt6_strain_energy_internal_force_tangent_matrix_jax(
            shell, integration, integration, integration
        )
    else:
        setup_time, (shell, eas, _) = elapsed(lambda: create_plate_fsdt7(modes))
        factory = lambda: fsdt7_strain_energy_internal_force_tangent_matrix_jax(
            shell, eas, integration, integration, integration
        )

    factory_time, (force, force_and_tangent) = elapsed(factory)
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    state = np.linspace(-1.0e-5, 1.0e-5, n_dof)
    cold_time, _ = elapsed(lambda: force_and_tangent(state))
    cold_force_time, _ = elapsed(lambda: force(state))
    hot_force_time, _ = elapsed(lambda: force(state))
    tangent_time, _ = elapsed(lambda: force_and_tangent(state))
    rss_end = process.memory_info().rss
    return {
        "theory": theory,
        "modes": modes,
        "integration": integration,
        "dof": n_dof,
        "setup_s": setup_time,
        "factory_s": factory_time,
        "cold_force_tangent_s": cold_time,
        "cold_force_s": cold_force_time,
        "hot_force_s": hot_force_time,
        "hot_force_tangent_s": tangent_time,
        "rss_increase_mb": (rss_end - rss_start) / 1024 ** 2,
    }


def profile_dense_operations(sizes):
    generator = np.random.default_rng(42)
    rows = []
    for size in sizes:
        matrix = generator.normal(size=(size, size))
        matrix = matrix @ matrix.T + np.eye(size)
        rectangular = np.column_stack((matrix, np.ones(size)))
        right_hand_side = np.ones(size + 1)
        augmented = np.vstack((rectangular, np.ones(size + 1)))
        solve_time, _ = elapsed(lambda: scipy.linalg.solve(augmented, right_hand_side))
        qr_time, _ = elapsed(lambda: scipy.linalg.qr(rectangular.T, mode="full"))
        eig_time, _ = elapsed(lambda: np.linalg.eigvals(-matrix))
        rows.append({
            "size": size,
            "dense_solve_s": solve_time,
            "full_qr_s": qr_time,
            "all_eigenvalues_s": eig_time,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--integration", type=int, default=4)
    parser.add_argument("--theories", nargs="+", choices=("fsdt6", "fsdt7"),
                        default=["fsdt6", "fsdt7"])
    parser.add_argument("--dense-sizes", type=int, nargs="+", default=[96, 216, 384])
    args = parser.parse_args()

    data = {
        "jax": [profile_theory(theory, modes, args.integration)
                for theory in args.theories for modes in args.modes],
        "continuation_dense_operations": profile_dense_operations(args.dense_sizes),
    }
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()

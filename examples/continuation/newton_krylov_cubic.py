"""Trace a cubic equilibrium path with matrix-free Newton-Krylov continuation.

The scalar equation ``x**3 - x + load = 0`` contains two turning points. It is
small enough to understand line by line while exercising the same callback API
used by large shell models. Run with ``--plot`` to display the live path.
"""

import argparse

import numpy as np

from shellpy.continuationpy import (
    Continuation3, Continuation3Options, KrylovOptions,
)
from shellpy.visualization import NonlinearAnalysisPlotter


def residual(state, model):
    """Return the equilibrium equation at ``state = [x, load]``."""
    x, load = state
    return np.array([x ** 3 - x + load])


def jacobian_vector_product(state, direction, model):
    """Return J @ direction directly, without constructing J."""
    x, _ = state
    dx, dload = direction
    return np.array([(3.0 * x ** 2 - 1.0) * dx + dload])


def structural_tangent_product(state, direction, model):
    """Return the displacement-tangent product used for stability."""
    x, _ = state
    return np.array([(3.0 * x ** 2 - 1.0) * direction[0]])


def dense_jacobian(state, model):
    """Optional safety fallback used only if the Krylov solver fails."""
    x, _ = state
    return np.array([[3.0 * x ** 2 - 1.0, 1.0]])


def command_line_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--step-size", type=float, default=0.04)
    parser.add_argument("--solver", choices=("lgmres", "gmres"), default="lgmres")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main():
    args = command_line_arguments()
    plotter = None
    if args.plot:
        plotter = NonlinearAnalysisPlotter("x", "load", title="Cubic equilibrium path")

    model = {
        "n": 1,
        "residual": residual,
        "jvp": jacobian_vector_product,
        "structural_jvp": structural_tangent_product,
        "jacobian": dense_jacobian,
        "boundary": np.array([[-2.0, 2.0], [-1.0, 1.0]]),
        "output_function": lambda state: (state[0], state[1], "x", "load"),
        "plotter": plotter,
    }
    options = Continuation3Options(
        maximum_steps=args.steps,
        initial_step=args.step_size,
        maximum_step=args.step_size,
        minimum_step=args.step_size / 1000,
        plot_real_time=args.plot,
        krylov=KrylovOptions(method=args.solver),
    )
    continuation = Continuation3(model, options)

    initial_state = np.array([0.0, 0.0])
    initial_tangent = np.array([1.0, 1.0]) / np.sqrt(2.0)
    branch = continuation.continue_branch(
        initial_state, initial_tangent, branch_name="cubic"
    )

    print(f"Accepted points: {len(branch)}")
    print(f"Performance counters: {continuation.statistics}")
    if plotter is not None:
        plotter.show()


if __name__ == "__main__":
    main()

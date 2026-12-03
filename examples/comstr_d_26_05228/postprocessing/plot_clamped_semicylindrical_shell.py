"""Compare saved Section 3.5 semicylinder results with the reference path."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .comparison_plotting import (
        RESULTS_DIRECTORY, add_output_arguments,
        append_optional_text_curve, render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        RESULTS_DIRECTORY, add_output_arguments,
        append_optional_text_curve, render_comparison,
    )

try:
    from .semicylindrical_shell_reference_curves import (
        load_clamped_semicylindrical_shell_reference_curves,
    )
except ImportError:  # Direct execution from this directory.
    from semicylindrical_shell_reference_curves import (
        load_clamped_semicylindrical_shell_reference_curves,
    )


def main(arguments=None):
    """Load both curves and display them with the common nonlinear plotter."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser, "clamped_semicylindrical_shell.png")
    options = parser.parse_args(arguments)

    curves = list(load_clamped_semicylindrical_shell_reference_curves())
    shellpy_results = [
        (
            "clamped_semicylindrical_shell_fsdt6_jax__14modos_14_14_14.txt",
            "FSDT6-JAX (m14, q14)", "blue", 0,
        ),
        (
            "clamped_semicylindrical_shell_fsdt7_eas_jax__14modos_14eas_14_14_14.txt",
            "FSDT7-EAS-JAX (m14, q14)", "red", 1,
        ),
    ]
    for filename, label, color, skiprows in shellpy_results:
        append_optional_text_curve(
            curves, RESULTS_DIRECTORY / filename, skiprows=skiprows,
            label=f"ShellPy {label}", color=color, linestyle="--",
        )
    return render_comparison(
        "Free-edge crown displacement [m]", "Load P [kN]",
        "Clamped semicylindrical shell",
        curves, options.output, show=not options.no_show,
    )


if __name__ == "__main__":
    main()

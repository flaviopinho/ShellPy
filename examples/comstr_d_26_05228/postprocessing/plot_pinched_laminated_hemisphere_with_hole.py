"""Compare Section 3.4 ShellPy, Abaqus, and published equilibrium paths."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .pinched_hemisphere_reference_curves import (
        load_pinched_hemisphere_reference_curves,
    )
except ImportError:  # Direct execution from this directory.
    from pinched_hemisphere_reference_curves import (
        load_pinched_hemisphere_reference_curves,
    )

try:
    from .comparison_plotting import (
        RESULTS_DIRECTORY, add_output_arguments, append_optional_text_curve,
        render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        RESULTS_DIRECTORY, add_output_arguments, append_optional_text_curve,
        render_comparison,
    )


def main(arguments=None):
    """Display all available curves without running a shell analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser, "pinched_laminated_hemisphere_with_hole.png")
    options = parser.parse_args(arguments)

    curves = list(load_pinched_hemisphere_reference_curves())
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "pinched_laminated_hemisphere_with_hole_fsdt6_jax__m12_q12.txt",
        skiprows=1, label="ShellPy FSDT6-JAX (m=12, q=12)",
        color="tab:blue", linestyle="--",
    )
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "pinched_laminated_hemisphere_with_hole_fsdt7_eas_jax__m12_q12.txt",
        skiprows=1, label="ShellPy FSDT7-EAS-JAX (m=12, q=12)",
        color="tab:red", linestyle="--",
    )
    return render_comparison(
        "Force P [lb]", "Inward radial displacement [in]",
        "Pinched laminated hemisphere with a hole",
        curves, options.output, show=not options.no_show,
    )


if __name__ == "__main__":
    main()

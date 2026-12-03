"""Compare Section 3.2 ShellPy results with the published arch path."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .comparison_plotting import (
        ABAQUS_DIRECTORY, REFERENCE_DIRECTORY, RESULTS_DIRECTORY,
        add_output_arguments,
        append_optional_text_curve, render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        ABAQUS_DIRECTORY, REFERENCE_DIRECTORY, RESULTS_DIRECTORY,
        add_output_arguments,
        append_optional_text_curve, render_comparison,
    )

from shellpy.visualization import ReferenceCurve


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser, "clamped_hinged_circular_arch.png")
    options = parser.parse_args(arguments)

    curves = [
        ReferenceCurve.from_file(
            REFERENCE_DIRECTORY /
            "clamped_hinged_circular_arch_kreja_schmidt_2006.csv",
            delimiter=",", label="Kreja and Schmidt (2006)", color="black",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY / "clamped_hinged_circular_arch_abaqus_c3d20.txt",
            label="Abaqus C3D20", color="tab:green", linestyle=":",
        ),
    ]
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "clamped_hinged_circular_arch_fsdt6_jax__m20_q50x1x4.txt",
        skiprows=1, label="ShellPy FSDT6-JAX (m20, q50x1x4)", color="tab:blue",
        linestyle="--",
    )
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "clamped_hinged_circular_arch_fsdt7_eas_jax__m20_q50x1x4.txt",
        skiprows=1, label="ShellPy FSDT7-EAS-JAX (m20, q50x1x4)",
        color="tab:red", linestyle="--",
    )
    return render_comparison(
        "Normalized downward crown displacement -u3/R",
        "Normalized force PR²/EI",
        "Clamped-hinged circular arch",
        curves, options.output, show=not options.no_show,
    )


if __name__ == "__main__":
    main()

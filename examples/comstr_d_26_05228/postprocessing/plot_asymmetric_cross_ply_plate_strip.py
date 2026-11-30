"""Compare Section 3.1 ShellPy paths with Kreja and Schmidt (2006)."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .comparison_plotting import (
        ABAQUS_DIRECTORY, REFERENCE_DIRECTORY, RESULTS_DIRECTORY,
        add_output_arguments,
        append_optional_jsonl_curve, render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        ABAQUS_DIRECTORY, REFERENCE_DIRECTORY, RESULTS_DIRECTORY,
        add_output_arguments,
        append_optional_jsonl_curve, render_comparison,
    )

from shellpy.visualization import ReferenceCurve


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser, "asymmetric_cross_ply_plate_strip.png")
    options = parser.parse_args(arguments)

    curves = [
        ReferenceCurve.from_file(
            REFERENCE_DIRECTORY /
            "asymmetric_cross_ply_plate_strip_kreja_schmidt_2006.txt",
            label="Kreja and Schmidt (2006)", color="black",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY / "asymmetric_cross_ply_plate_abaqus_c3d20.txt",
            label="Abaqus C3D20", color="tab:green", linestyle=":",
        ),
    ]
    append_optional_jsonl_curve(
        curves,
        RESULTS_DIRECTORY /
        "asymmetric_cross_ply_plate_strip_fsdt6_jax__m8_q8.jsonl",
        label="ShellPy FSDT6-JAX (m=8, q=8)", color="tab:blue",
        linestyle="--",
    )
    append_optional_jsonl_curve(
        curves,
        RESULTS_DIRECTORY /
        "asymmetric_cross_ply_plate_strip_fsdt7_eas_jax__m8_q8.jsonl",
        label="ShellPy FSDT7-EAS-JAX (m=8, q=8)", color="tab:red",
        linestyle="--",
    )
    return render_comparison(
        "Normalized central deflection -u3/h",
        "Pressure load [lb/in²]",
        "Asymmetric cross-ply plate strip",
        curves, options.output, show=not options.no_show,
    )


if __name__ == "__main__":
    main()

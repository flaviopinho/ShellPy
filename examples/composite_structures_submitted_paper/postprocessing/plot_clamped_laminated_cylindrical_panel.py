"""Compare saved Section 3.3 panel results with Abaqus and published data."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .comparison_plotting import (
        ABAQUS_DIRECTORY, REFERENCE_DIRECTORY, RESULTS_DIRECTORY,
        add_output_arguments, append_optional_text_curve,
        curve_from_decimal_comma_pairs, render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        ABAQUS_DIRECTORY, REFERENCE_DIRECTORY, RESULTS_DIRECTORY,
        add_output_arguments, append_optional_text_curve,
        curve_from_decimal_comma_pairs, render_comparison,
    )

from shellpy.visualization import ReferenceCurve


def main(arguments=None):
    """Load all available equilibrium paths and display one comparison plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser, "clamped_laminated_cylindrical_panel.png")
    options = parser.parse_args(arguments)

    curves = [
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY /
            "clamped_laminated_cylindrical_panel_abaqus_s4r.txt",
            label="Abaqus S4R (this work)", color="tab:green",
            linestyle="--",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY /
            "clamped_laminated_cylindrical_panel_abaqus_c3d20.txt",
            label="Abaqus C3D20 (this work)", color="tab:orange",
            linestyle=":", marker="^", markersize=3,
        ),
        curve_from_decimal_comma_pairs(
            REFERENCE_DIRECTORY /
            "clamped_laminated_cylindrical_panel_lrt56_kreja_schmidt_2006.txt",
            label="Kreja and Schmidt (2006), LRT56", color="purple",
            linestyle="-.", marker="s", markersize=3,
        ),
    ]
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "clamped_laminated_cylindrical_panel_fsdt7_eas_jax__m8_q10.txt",
        skiprows=1, label="ShellPy FSDT7-EAS-JAX (m8, q10)", color="tab:red",
        linestyle="--",
    )
    return render_comparison(
        "Central displacement [in]", "Load P [lb]",
        "Clamped laminated cylindrical panel",
        curves, options.output, show=not options.no_show,
    )


if __name__ == "__main__":
    main()

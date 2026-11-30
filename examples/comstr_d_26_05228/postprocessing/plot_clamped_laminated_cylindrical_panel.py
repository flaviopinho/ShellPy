"""Plot the Section 3.3 panel paths used in the revised manuscript."""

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
            "clamped_laminated_cylindrical_panel_abaqus_"
            "c3d20_40x40x8_dispctrl.txt",
            label=r"Abaqus C3D20 ($40\times40\times8$)", color="black",
            linestyle="-",
        ),
        curve_from_decimal_comma_pairs(
            REFERENCE_DIRECTORY /
            "clamped_laminated_cylindrical_panel_lrt56_kreja_schmidt_2006.txt",
            label="Kreja and Schmidt (2006), LRT56", color="tab:green",
            linestyle=":",
        ),
    ]
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "clamped_laminated_cylindrical_panel_fsdt6_jax__m12_q8_z8.txt",
        skiprows=1, label="Six-parameter Ritz", color="tab:red",
        linestyle="-",
    )
    append_optional_text_curve(
        curves,
        RESULTS_DIRECTORY /
        "clamped_laminated_cylindrical_panel_fsdt7_eas_jax__m12_q12_z8.txt",
        skiprows=1, label="Seven-parameter EAS--Ritz", color="tab:blue",
        linestyle="-",
    )
    return render_comparison(
        "Central displacement [in]", "Load P [lb]",
        "Clamped laminated cylindrical panel",
        curves, options.output, show=not options.no_show,
    )


if __name__ == "__main__":
    main()

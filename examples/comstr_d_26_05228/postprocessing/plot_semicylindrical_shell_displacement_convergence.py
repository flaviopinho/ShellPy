"""Plot displacement-space convergence for the clamped semicylinder."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .comparison_plotting import (
        ABAQUS_DIRECTORY, RESULTS_DIRECTORY, add_output_arguments,
        append_optional_text_curve, render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        ABAQUS_DIRECTORY, RESULTS_DIRECTORY, add_output_arguments,
        append_optional_text_curve, render_comparison,
    )

from shellpy.visualization import ReferenceCurve


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(
        parser, "semicylindrical_shell_displacement_convergence.png"
    )
    options = parser.parse_args(arguments)
    curves = [ReferenceCurve.from_file(
        ABAQUS_DIRECTORY / "reviewer_studies" /
        "semicylinder_mesh_convergence" /
        "Abaqus_C3D20_40x40x2_reference_displacement_m_load_kN.txt",
        skiprows=1, label="Abaqus C3D20 (40x40x2)", color="black",
    )]
    cases = (
        ("6modos_12eas_14_14_14", "6 modes (217 coordinates)"),
        ("8modos_12eas_14_14_14", "8 modes (385 coordinates)"),
        ("10modos_12eas_14_14_14", "10 modes (601 coordinates)"),
        ("14modos_14eas_14_14_14", "14 modes (1176 coordinates)"),
    )
    for index, (suffix, label) in enumerate(cases):
        append_optional_text_curve(
            curves, RESULTS_DIRECTORY /
            f"clamped_semicylindrical_shell_fsdt7_eas_jax__{suffix}.txt",
            skiprows=1, label=label, color=f"C{index}", linestyle="--",
        )
    return render_comparison(
        "Central deflection [m]", "Force [kN]",
        "Displacement approximation convergence", curves, options.output,
        show=not options.no_show,
    )


if __name__ == "__main__":
    main()

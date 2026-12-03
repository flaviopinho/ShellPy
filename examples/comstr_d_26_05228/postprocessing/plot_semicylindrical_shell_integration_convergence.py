"""Plot surface-integration convergence for the clamped semicylinder."""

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
        parser, "semicylindrical_shell_integration_convergence.png"
    )
    options = parser.parse_args(arguments)
    curves = [ReferenceCurve.from_file(
        ABAQUS_DIRECTORY / "reviewer_studies" /
        "semicylinder_mesh_convergence" /
        "Abaqus_C3D20_40x40x2_reference_displacement_m_load_kN.txt",
        skiprows=1, label="Abaqus C3D20 (40x40x2)", color="black",
    )]
    cases = (
        ("4_4_4", "4 subsections"),
        ("8_8_8", "8 subsections"),
        ("nu0.3_12_12_12", "12 subsections"),
    )
    for index, (suffix, label) in enumerate(cases):
        append_optional_text_curve(
            curves, RESULTS_DIRECTORY /
            "clamped_semicylindrical_shell_fsdt7_eas_jax__14modos_14eas_"
            f"{suffix}.txt",
            skiprows=1, label=label, color=f"C{index}", linestyle="--",
        )
    return render_comparison(
        "Central deflection [m]", "Force [kN]",
        "Integration convergence", curves, options.output,
        show=not options.no_show,
    )


if __name__ == "__main__":
    main()

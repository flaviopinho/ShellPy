"""Plot C3D20 mesh convergence for the clamped semicylinder."""

import argparse
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

try:
    from .comparison_plotting import (
        ABAQUS_DIRECTORY, add_output_arguments, render_comparison,
    )
except ImportError:  # Direct execution from this directory.
    from comparison_plotting import (
        ABAQUS_DIRECTORY, add_output_arguments, render_comparison,
    )

from shellpy.visualization import ReferenceCurve


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(
        parser, "semicylindrical_shell_fem_mesh_convergence.png"
    )
    options = parser.parse_args(arguments)
    directory = (ABAQUS_DIRECTORY / "reviewer_studies" /
                 "semicylinder_mesh_convergence")
    curves = []
    for index, mesh in enumerate((6, 10, 20, 30, 40)):
        qualifier = "_reference" if mesh in (30, 40) else ""
        curves.append(ReferenceCurve.from_file(
            directory /
            f"Abaqus_C3D20_{mesh}x{mesh}x2{qualifier}_displacement_m_load_kN.txt",
            skiprows=1, label=f"C3D20 {mesh}x{mesh}x2", color=f"C{index}",
        ))
    return render_comparison(
        "Central deflection [m]", "Force [kN]",
        "C3D20 mesh convergence", curves, options.output,
        show=not options.no_show,
    )


if __name__ == "__main__":
    main()

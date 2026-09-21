"""Reference curves shared by the clamped-semicylinder examples."""

from pathlib import Path

from shellpy.visualization import ReferenceCurve


REFERENCE_DIRECTORY = Path(__file__).parents[1] / "references"
ABAQUS_DIRECTORY = REFERENCE_DIRECTORY / "abaqus"


def load_clamped_semicylindrical_shell_reference_curves():
    """Load the published S4R benchmark and present C3D20 path."""
    return (
        ReferenceCurve.from_file(
            REFERENCE_DIRECTORY /
            "clamped_semicylindrical_shell_sze_liu_lo_2004_abaqus_s4r.txt",
            delimiter=";", y_scale=1.0 / 1000.0,
            label="Sze, Liu, and Lo (2004), Abaqus S4R", color="black",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY /
            "clamped_semicylindrical_shell_abaqus_c3d20.txt",
            label="Abaqus C3D20 (this work)", color="purple",
            linestyle=":",
        ),
    )

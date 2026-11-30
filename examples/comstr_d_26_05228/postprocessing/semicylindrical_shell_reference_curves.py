"""Reference curves shared by the clamped-semicylinder examples."""

from pathlib import Path

from shellpy.visualization import ReferenceCurve


REFERENCE_DIRECTORY = Path(__file__).parents[1] / "references"
ABAQUS_DIRECTORY = REFERENCE_DIRECTORY / "abaqus"


def load_clamped_semicylindrical_shell_reference_curves():
    """Load the published benchmark and the present C3D20 path."""
    return (
        ReferenceCurve.from_file(
            REFERENCE_DIRECTORY /
            "clamped_semicylindrical_shell_sze_liu_lo_2004.txt",
            delimiter=";",
            label="Sze, Liu, and Lo (2004)", color="black",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY /
            "reviewer_studies" / "semicylinder_mesh_convergence" /
            "Abaqus_C3D20_40x40x2_reference_displacement_m_load_kN.txt",
            label="Abaqus C3D20 (this work)", color="purple",
            linestyle=":",
        ),
    )

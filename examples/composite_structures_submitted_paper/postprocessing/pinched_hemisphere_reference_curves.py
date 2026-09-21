"""Reference curves shared by the pinched-hemisphere examples."""

from pathlib import Path

from shellpy.visualization import ReferenceCurve


REFERENCE_DIRECTORY = Path(__file__).parents[1] / "references"
ABAQUS_DIRECTORY = REFERENCE_DIRECTORY / "abaqus"


def load_pinched_hemisphere_reference_curves():
    """Load the published and newly calculated Abaqus equilibrium paths."""
    return (
        ReferenceCurve.from_file(
            REFERENCE_DIRECTORY /
            "pinched_laminated_hemisphere_lrt56_kreja_schmidt_2006.txt",
            x_scale=2.0,
            label="Kreja and Schmidt (2006), LRT56 (P x 2)", color="red",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY /
            "pinched_laminated_hemisphere_with_hole_abaqus_s4r.txt",
            label="Abaqus S4R (this work)", color="green", linestyle="--",
        ),
        ReferenceCurve.from_file(
            ABAQUS_DIRECTORY /
            "pinched_laminated_hemisphere_with_hole_abaqus_c3d20.txt",
            label="Abaqus C3D20 (this work)", color="purple", linestyle="None",
            marker="x", markersize=4.0,
        ),
    )

"""Generate the complete S4R model of the clamped semicylindrical shell.

This is the finite-element counterpart of the ShellPy Section 3.5 examples
and Problem 6 of Sze, Liu, and Lo (2004).  The complete semicylinder is used:
no circumferential symmetry reduction or fractional point load is required.
The x=0 circumferential edge is fully clamped.  Vertical displacement and
rotation about the global y-axis are restrained on both longitudinal edges.
"""

import argparse
import math
from pathlib import Path

try:
    from .abaqus_inp import (
        CompositePly,
        OrthotropicMaterial,
        ParametricShellModel,
        PointLoad,
        RiksStep,
    )
except ImportError:  # Direct execution: python path/to/this_script.py
    from abaqus_inp import (
        CompositePly,
        OrthotropicMaterial,
        ParametricShellModel,
        PointLoad,
        RiksStep,
    )


RADIUS = 1.016
LENGTH = 3.048
THICKNESS = 0.03
YOUNG_MODULUS = 2.0685e7
POISSON_RATIO = 0.3
SHEAR_MODULUS = YOUNG_MODULUS / (2.0 * (1.0 + POISSON_RATIO))

# The ShellPy half-model applies 500 N at its symmetry boundary.  The complete
# model therefore carries 1000 N times the Riks load proportionality factor.
# Consequently, the numerical LPF is also the physical point load in kN.
REFERENCE_LOAD = 1000.0


def middle_surface(axial_coordinate, angle):
    """Return the complete semicylindrical middle surface."""
    return (
        axial_coordinate,
        RADIUS * math.sin(angle),
        RADIUS * math.cos(angle),
    )


def local_basis(axial_coordinate, angle):
    """Return axial, circumferential and outward-normal unit vectors."""
    del axial_coordinate
    return (
        (1.0, 0.0, 0.0),
        (0.0, math.cos(angle), -math.sin(angle)),
        (0.0, math.sin(angle), math.cos(angle)),
    )


def create_model(elements_axial=80, elements_circumferential=90):
    """Build the complete S4R benchmark model without symmetry planes."""
    if elements_circumferential % 2:
        raise ValueError(
            "elements_circumferential must be even so the crown load "
            "coincides with a mesh node"
        )

    material = OrthotropicMaterial(
        "ISOTROPIC",
        (
            YOUNG_MODULUS, YOUNG_MODULUS, YOUNG_MODULUS,
            POISSON_RATIO, POISSON_RATIO, POISSON_RATIO,
            SHEAR_MODULUS, SHEAR_MODULUS, SHEAR_MODULUS,
        ),
    )
    clamped = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # At theta=+/-pi/2, local U2 is the global vertical displacement (up to
    # sign), and local UR3 is rotation about the global y-axis (up to sign).
    longitudinal_support = (None, 0.0, None, None, None, 0.0)

    return ParametricShellModel(
        name="clamped_semicylindrical_shell_s4r",
        description=(
            "Complete clamped semicylindrical shell with an end point load, "
            "manuscript Section 3.5"
        ),
        surface=middle_surface,
        local_basis=local_basis,
        xi1_bounds=(0.0, LENGTH),
        xi2_bounds=(-math.pi / 2.0, math.pi / 2.0),
        elements_xi1=elements_axial,
        elements_xi2=elements_circumferential,
        materials=(material,),
        plies=(CompositePly(THICKNESS, material.name, 0.0),),
        edge_boundary_conditions={
            "xi1_L": clamped,
            "xi2_L": longitudinal_support,
            "xi2_R": longitudinal_support,
        },
        point_loads=(
            PointLoad(
                "downward crown load at the free edge",
                LENGTH, 0.0, (0.0, 0.0, -REFERENCE_LOAD),
            ),
        ),
        riks_step=RiksStep(
            initial_arc_length=0.002,
            total_arc_length=4.0,
            minimum_arc_length=1.0e-7,
            maximum_arc_length=0.02,
            maximum_lpf=2.0,
            maximum_increments=5000,
            field_output_frequency=5,
        ),
    )


def command_line_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements-axial", type=int, default=80)
    parser.add_argument("--elements-circumferential", type=int, default=80)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("generated") /
        "clamped_semicylindrical_shell_s4r.inp",
    )
    return parser.parse_args()


def main():
    options = command_line_arguments()
    model = create_model(
        options.elements_axial, options.elements_circumferential
    )
    summary = model.write(options.output)
    print(
        "Generated %s (%d nodes, %d S4R elements, load node %s)"
        % (
            summary.path,
            summary.number_of_nodes,
            summary.number_of_elements,
            summary.load_nodes[0],
        )
    )


if __name__ == "__main__":
    main()

"""Generate the full Abaqus S4R model of the clamped cylindrical panel.

This is the finite-element counterpart of
``clamped_laminated_cylindrical_panel_fsdt7_eas_jax_sym.py``. The complete panel
is modeled over ``x in [-L, L]`` and ``theta in [-beta, beta]``; no symmetry
boundary conditions are used. The two curved edges are clamped and a central
radial point load is followed with the static Riks method.

The benchmark dimensions, lamina properties and stacking sequence are those
used by the ShellPy analysis for manuscript Section 3.3.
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


RADIUS = 12.0
HALF_LENGTH = 5.5
HALF_ANGLE = 0.5
THICKNESS = 0.04

E11 = 20.46e6
E22 = 4.092e6
NU12 = 0.313
G12 = 2.53704e6
G13 = 2.53704e6
G23 = 1.26852e6

STACKING_SEQUENCE_DEGREES = (0.0, 90.0, 0.0, 90.0,
                             90.0, 0.0, 90.0, 0.0)
REFERENCE_LOAD = 400.0  # lb; Abaqus multiplies this by the Riks LPF.


def middle_surface(axial_coordinate, angle):
    """Return the same cylindrical middle surface used by ShellPy."""
    return (
        axial_coordinate,
        RADIUS * math.sin(angle),
        RADIUS * math.cos(angle),
    )


def material_basis(axial_coordinate, angle):
    """Return axial, circumferential and outward-normal unit vectors."""
    del axial_coordinate
    return (
        (1.0, 0.0, 0.0),
        (0.0, math.cos(angle), -math.sin(angle)),
        (0.0, math.sin(angle), math.cos(angle)),
    )


def create_model(elements_axial=50, elements_circumferential=50):
    """Build the complete panel model without exploiting symmetry."""
    material = OrthotropicMaterial(
        "LAMINA",
        (E11, E22, E22, NU12, NU12, NU12, G12, G13, G23),
    )
    plies = tuple(
        CompositePly(
            THICKNESS / len(STACKING_SEQUENCE_DEGREES),
            material.name,
            angle,
        )
        for angle in STACKING_SEQUENCE_DEGREES
    )
    clamped = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return ParametricShellModel(
        name="clamped_laminated_cylindrical_panel_s4r",
        description=(
            "Full clamped laminated cylindrical panel, manuscript Section 3.3"
        ),
        surface=middle_surface,
        local_basis=material_basis,
        xi1_bounds=(-HALF_LENGTH, HALF_LENGTH),
        xi2_bounds=(-HALF_ANGLE, HALF_ANGLE),
        elements_xi1=elements_axial,
        elements_xi2=elements_circumferential,
        materials=(material,),
        plies=plies,
        edge_boundary_conditions={"xi2_L": clamped, "xi2_R": clamped},
        point_loads=(
            PointLoad(
                "central inward radial load", 0.0, 0.0,
                (0.0, 0.0, -REFERENCE_LOAD),
            ),
        ),
        riks_step=RiksStep(
            initial_arc_length=0.005,
            total_arc_length=2.0,
            minimum_arc_length=1.0e-7,
            maximum_arc_length=0.02,
            maximum_lpf=1.10,
            maximum_increments=2000,
            field_output_frequency=10,
        ),
    )


def command_line_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements-axial", type=int, default=50)
    parser.add_argument("--elements-circumferential", type=int, default=50)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("generated") /
        "clamped_laminated_cylindrical_panel_s4r.inp",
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

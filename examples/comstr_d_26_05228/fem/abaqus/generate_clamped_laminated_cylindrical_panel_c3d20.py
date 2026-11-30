"""Generate the full C3D20 model of the clamped laminated panel.

This solid model has the same complete geometry, stacking sequence, material
properties, load and static Riks controls as the corresponding S4R generator.
Every laminate ply is represented by one quadratic brick through the
thickness, giving eight solid elements through the panel thickness.  The
default in-plane mesh is deliberately moderate for preliminary nonlinear
runs; the command-line options retain the finer meshes for convergence work.
"""

import argparse
import math
from pathlib import Path

try:
    from .abaqus_inp import CompositePly, OrthotropicMaterial, PointLoad, RiksStep
    from .abaqus_solid_inp import ParametricSolidModel, solid_layers_from_plies
except ImportError:  # Direct execution: python path/to/this_script.py
    from abaqus_inp import CompositePly, OrthotropicMaterial, PointLoad, RiksStep
    from abaqus_solid_inp import ParametricSolidModel, solid_layers_from_plies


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

STACKING_SEQUENCE_DEGREES = (
    0.0, 90.0, 0.0, 90.0, 90.0, 0.0, 90.0, 0.0,
)
REFERENCE_LOAD = 400.0  # lb; multiplied by the Riks load proportionality factor.


def middle_surface(axial_coordinate, angle):
    """Return the cylindrical middle surface used by the ShellPy model."""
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


def create_model(elements_axial=20, elements_circumferential=20,
                 element_type="C3D20"):
    """Build the complete eight-ply panel using one solid element per ply."""
    if elements_axial % 2 or elements_circumferential % 2:
        raise ValueError(
            "Both in-plane element counts must be even so the central load "
            "coincides with a mesh node"
        )
    material = OrthotropicMaterial(
        "LAMINA",
        (E11, E22, E22, NU12, NU12, NU12, G12, G13, G23),
    )
    physical_plies = tuple(
        CompositePly(
            THICKNESS / len(STACKING_SEQUENCE_DEGREES),
            material.name,
            angle,
        )
        for angle in STACKING_SEQUENCE_DEGREES
    )
    layers = solid_layers_from_plies(physical_plies)
    clamped = (0.0, 0.0, 0.0)
    return ParametricSolidModel(
        name="clamped_laminated_cylindrical_panel_c3d20",
        description=(
            "Full clamped laminated cylindrical panel with C3D20 elements, "
            "manuscript Section 3.3"
        ),
        surface=middle_surface,
        local_basis=material_basis,
        xi1_bounds=(-HALF_LENGTH, HALF_LENGTH),
        xi2_bounds=(-HALF_ANGLE, HALF_ANGLE),
        elements_xi1=elements_axial,
        elements_xi2=elements_circumferential,
        materials=(material,),
        layers=layers,
        face_boundary_conditions={"xi2_L": clamped, "xi2_R": clamped},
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
        element_type=element_type,
    )


def command_line_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--elements-axial", type=int, default=20,
        help="axial elements; use 50 to reproduce the previous fine mesh",
    )
    parser.add_argument(
        "--elements-circumferential", type=int, default=20,
        help=(
            "circumferential elements; use 50 to reproduce the previous "
            "fine mesh"
        ),
    )
    parser.add_argument(
        "--element-type", choices=("C3D20", "C3D20R"), default="C3D20",
        help="C3D20 uses full integration; C3D20R uses reduced integration",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("generated") /
        "clamped_laminated_cylindrical_panel_c3d20.inp",
    )
    return parser.parse_args()


def main():
    options = command_line_arguments()
    model = create_model(
        options.elements_axial,
        options.elements_circumferential,
        options.element_type,
    )
    summary = model.write(options.output)
    print(
        "Generated %s (%d nodes, %d %s elements, %d through thickness, "
        "load node %s)"
        % (
            summary.path,
            summary.number_of_nodes,
            summary.number_of_elements,
            options.element_type,
            summary.elements_through_thickness,
            summary.load_nodes[0],
        )
    )


if __name__ == "__main__":
    main()

"""Generate the complete C3D20 model of the clamped semicylindrical shell.

The geometry, material, physical point-load resultant and translational
supports match the S4R generator.  The isotropic shell is represented by at
least two quadratic solid elements through the thickness.  C3D20 has no
independent rotational degrees of freedom; the longitudinal-edge condition is
therefore imposed as zero global vertical displacement through both side
faces, while the x=0 face is fully clamped in translation.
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


RADIUS = 1.016
LENGTH = 3.048
THICKNESS = 0.03
YOUNG_MODULUS = 2.0685e7
POISSON_RATIO = 0.3
SHEAR_MODULUS = YOUNG_MODULUS / (2.0 * (1.0 + POISSON_RATIO))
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


def create_model(elements_axial=16, elements_circumferential=16,
                 elements_through_thickness=2, element_type="C3D20"):
    """Build the complete quadratic-solid model without symmetry planes."""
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
    physical_layer = CompositePly(THICKNESS, material.name, 0.0)
    layers = solid_layers_from_plies(
        (physical_layer,), elements_through_thickness
    )

    return ParametricSolidModel(
        name="clamped_semicylindrical_shell_c3d20",
        description=(
            "Complete clamped semicylindrical shell with an end point load "
            "and C3D20 elements, manuscript Section 3.5"
        ),
        surface=middle_surface,
        local_basis=local_basis,
        xi1_bounds=(0.0, LENGTH),
        xi2_bounds=(-math.pi / 2.0, math.pi / 2.0),
        elements_xi1=elements_axial,
        elements_xi2=elements_circumferential,
        materials=(material,),
        layers=layers,
        face_boundary_conditions={
            "xi1_L": (0.0, 0.0, 0.0),
            "xi2_L": (None, None, 0.0),
            "xi2_R": (None, None, 0.0),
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
        element_type=element_type,
    )


def command_line_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements-axial", type=int, default=30)
    parser.add_argument("--elements-circumferential", type=int, default=30)
    parser.add_argument(
        "--elements-through-thickness", type=int, default=2,
        help="minimum is 2 because the benchmark has one material layer",
    )
    parser.add_argument(
        "--element-type", choices=("C3D20", "C3D20R"), default="C3D20",
        help="C3D20 uses full integration; C3D20R uses reduced integration",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("generated") /
        "clamped_semicylindrical_shell_c3d20.inp",
    )
    return parser.parse_args()


def main():
    options = command_line_arguments()
    model = create_model(
        options.elements_axial,
        options.elements_circumferential,
        options.elements_through_thickness,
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

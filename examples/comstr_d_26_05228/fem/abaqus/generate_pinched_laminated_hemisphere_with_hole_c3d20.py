"""Generate the full C3D20 model of the pinched perforated hemisphere.

The complete 360-degree geometry, orthotropic material, four point loads,
minimal rigid-body supports and static Riks controls match the S4R generator.
The benchmark has one physical lamina; by default it is represented by three
quadratic solid elements through the thickness. The default mesh is intended
for the refined comparison with the shell model. Use the command-line options
to select the intermediate mesh or perform a convergence study.
"""

import argparse
import math
from pathlib import Path

try:
    from .abaqus_inp import (
        CompositePly,
        MinimalSupport,
        OrthotropicMaterial,
        PointLoad,
        RiksStep,
    )
    from .abaqus_solid_inp import ParametricSolidModel, solid_layers_from_plies
except ImportError:  # Direct execution: python path/to/this_script.py
    from abaqus_inp import (
        CompositePly,
        MinimalSupport,
        OrthotropicMaterial,
        PointLoad,
        RiksStep,
    )
    from abaqus_solid_inp import ParametricSolidModel, solid_layers_from_plies


RADIUS = 10.0
HOLE_ANGLE = math.radians(18.0)
THICKNESS = 0.08

E11 = 20.46e6
E22 = 4.092e6
NU12 = 0.313
G12 = 2.53704e6
G13 = 2.53704e6
G23 = 1.26852e6

# ShellPy uses pi/2, so the stiff E11 direction is azimuthal.
LAMINA_ANGLE_DEGREES = 90.0
REFERENCE_LOAD_AT_EACH_POINT = 800.0  # lb, multiplied by the Riks LPF.


def middle_surface(polar_angle, azimuthal_angle):
    """Return the spherical middle surface used by ShellPy."""
    sine = math.sin(polar_angle)
    return (
        RADIUS * sine * math.cos(azimuthal_angle),
        RADIUS * sine * math.sin(azimuthal_angle),
        RADIUS * math.cos(polar_angle),
    )


def material_basis(polar_angle, azimuthal_angle):
    """Return polar, azimuthal and outward-normal unit vectors."""
    sine = math.sin(polar_angle)
    cosine = math.cos(polar_angle)
    cosine_azimuth = math.cos(azimuthal_angle)
    sine_azimuth = math.sin(azimuthal_angle)
    return (
        (cosine * cosine_azimuth, cosine * sine_azimuth, -sine),
        (-sine_azimuth, cosine_azimuth, 0.0),
        (sine * cosine_azimuth, sine * sine_azimuth, cosine),
    )


def create_model(elements_polar=32, elements_azimuthal=128,
                 elements_through_thickness=3, element_type="C3D20"):
    """Build the complete periodic solid model without symmetry planes."""
    if elements_azimuthal % 8:
        raise ValueError(
            "elements_azimuthal must be a multiple of 8 so all loads and "
            "minimal supports coincide with nodes"
        )
    material = OrthotropicMaterial(
        "LAMINA",
        (E11, E22, E22, NU12, NU12, NU12, G12, G13, G23),
    )
    physical_ply = CompositePly(
        THICKNESS, material.name, LAMINA_ANGLE_DEGREES
    )
    layers = solid_layers_from_plies(
        (physical_ply,), elements_through_thickness
    )
    loads = (
        PointLoad(
            "inward load at positive x", math.pi / 2.0, 0.0,
            (0.0, 0.0, -REFERENCE_LOAD_AT_EACH_POINT),
        ),
        PointLoad(
            "outward load at positive y", math.pi / 2.0, math.pi / 2.0,
            (0.0, 0.0, REFERENCE_LOAD_AT_EACH_POINT),
        ),
        PointLoad(
            "inward load at negative x", math.pi / 2.0, math.pi,
            (0.0, 0.0, -REFERENCE_LOAD_AT_EACH_POINT),
        ),
        PointLoad(
            "outward load at negative y", math.pi / 2.0,
            3.0 * math.pi / 2.0,
            (0.0, 0.0, REFERENCE_LOAD_AT_EACH_POINT),
        ),
    )
    supports = (
        MinimalSupport("REMOVE_RIGID_A", HOLE_ANGLE, math.pi / 4.0, (1, 2, 3)),
        MinimalSupport("REMOVE_RIGID_B", HOLE_ANGLE, 3.0 * math.pi / 4.0, (2, 3)),
        MinimalSupport("REMOVE_RIGID_C", HOLE_ANGLE, 5.0 * math.pi / 4.0, (3,)),
    )
    return ParametricSolidModel(
        name="pinched_laminated_hemisphere_with_hole_c3d20",
        description=(
            "Full pinched laminated hemisphere with an 18-degree hole and "
            "C3D20 elements, manuscript Section 3.4"
        ),
        surface=middle_surface,
        local_basis=material_basis,
        xi1_bounds=(HOLE_ANGLE, math.pi / 2.0),
        xi2_bounds=(0.0, 2.0 * math.pi),
        elements_xi1=elements_polar,
        elements_xi2=elements_azimuthal,
        periodic_xi2=True,
        materials=(material,),
        layers=layers,
        face_boundary_conditions={},
        point_loads=loads,
        minimal_supports=supports,
        riks_step=RiksStep(
            initial_arc_length=0.002,
            total_arc_length=3.0,
            minimum_arc_length=1.0e-7,
            maximum_arc_length=0.01,
            maximum_lpf=1.10,
            maximum_increments=10000,
            field_output_frequency=10,
        ),
        element_type=element_type,
    )


def command_line_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--elements-polar", type=int, default=32,
        help="polar elements; use 24 for an intermediate mesh",
    )
    parser.add_argument(
        "--elements-azimuthal", type=int, default=128,
        help=(
            "azimuthal elements (multiple of 8); use 96 for an "
            "intermediate mesh"
        ),
    )
    parser.add_argument(
        "--elements-through-thickness", type=int, default=3,
        help=(
            "solid elements through the single physical lamina; the default "
            "is unchanged when refining the surface mesh"
        ),
    )
    parser.add_argument(
        "--element-type", choices=("C3D20", "C3D20R"), default="C3D20",
        help="C3D20 uses full integration; C3D20R uses reduced integration",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("generated") /
        "pinched_laminated_hemisphere_with_hole_c3d20.inp",
    )
    return parser.parse_args()


def main():
    options = command_line_arguments()
    model = create_model(
        options.elements_polar,
        options.elements_azimuthal,
        options.elements_through_thickness,
        options.element_type,
    )
    summary = model.write(options.output)
    print(
        "Generated %s (%d nodes, %d %s elements, %d through thickness, "
        "load nodes %s)"
        % (
            summary.path,
            summary.number_of_nodes,
            summary.number_of_elements,
            options.element_type,
            summary.elements_through_thickness,
            summary.load_nodes,
        )
    )


if __name__ == "__main__":
    main()

"""Write structured Abaqus C3D20 models around a parametric middle surface.

The geometry follows the ShellPy description ``r(xi1, xi2)``.  Quadratic
twenty-node bricks are created by offsetting the middle surface along its
normal.  Every physical laminate ply occupies one element through the
thickness.  A single-ply shell can be split into two or more solid elements.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path

try:
    from .abaqus_inp import (
        CompositePly,
        MinimalSupport,
        OrthotropicMaterial,
        ParametricShellModel,
        PointLoad,
        RiksStep,
        _format_number,
        _orthonormal_basis,
    )
except ImportError:  # Direct execution from this directory.
    from abaqus_inp import (
        CompositePly,
        MinimalSupport,
        OrthotropicMaterial,
        ParametricShellModel,
        PointLoad,
        RiksStep,
        _format_number,
        _orthonormal_basis,
    )


@dataclass(frozen=True)
class SolidGenerationSummary:
    """Description of a generated quadratic solid model."""

    path: Path
    number_of_nodes: int
    number_of_elements: int
    elements_through_thickness: int
    load_nodes: tuple


def solid_layers_from_plies(plies, minimum_single_ply_elements=2):
    """Convert laminate plies into homogeneous solid-element layers.

    Laminates retain exactly one element for every supplied ply.  A model with
    one ply is subdivided uniformly because one solid element through the
    thickness gives little resolution for checking the three-dimensional
    stress field.
    """
    plies = tuple(plies)
    if not plies:
        raise ValueError("At least one physical ply is required")
    if len(plies) > 1:
        return plies
    if minimum_single_ply_elements < 2:
        raise ValueError(
            "A single-ply solid model requires at least two elements "
            "through the thickness"
        )
    ply = plies[0]
    return tuple(
        CompositePly(
            thickness=ply.thickness / minimum_single_ply_elements,
            material=ply.material,
            angle_degrees=ply.angle_degrees,
            integration_points=ply.integration_points,
        )
        for _ in range(minimum_single_ply_elements)
    )


def _append_labels(lines, labels, labels_per_line=16):
    labels = tuple(labels)
    for start in range(0, len(labels), labels_per_line):
        lines.append(", ".join(str(value) for value in labels[
            start:start + labels_per_line
        ]))


def _rotate_in_plane(first, second, angle_degrees):
    angle = math.radians(angle_degrees)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    material_first = tuple(
        cosine * first[index] + sine * second[index]
        for index in range(3)
    )
    material_second = tuple(
        -sine * first[index] + cosine * second[index]
        for index in range(3)
    )
    return material_first, material_second


@dataclass
class ParametricSolidModel:
    """Complete C3D20 model obtained by extruding a parametric middle surface.

    Face boundary-condition values are global translations ``(U1, U2, U3)``.
    Point loads retain the local surface basis used by the S4R generator. Each
    shell force resultant is divided equally between coincident nodes on the
    inner and outer faces, producing no artificial moment about the middle
    surface. Displacements are monitored on the middle surface.
    """

    name: str
    description: str
    surface: object
    local_basis: object
    xi1_bounds: tuple
    xi2_bounds: tuple
    elements_xi1: int
    elements_xi2: int
    materials: tuple
    layers: tuple
    face_boundary_conditions: dict
    point_loads: tuple
    riks_step: RiksStep
    minimal_supports: tuple = field(default_factory=tuple)
    periodic_xi2: bool = False
    element_type: str = "C3D20"

    @property
    def thickness(self):
        return sum(layer.thickness for layer in self.layers)

    def _validate(self):
        if self.element_type not in {"C3D20", "C3D20R"}:
            raise ValueError("element_type must be C3D20 or C3D20R")
        if self.elements_xi1 <= 0 or self.elements_xi2 <= 0:
            raise ValueError("In-plane element counts must be positive")
        if self.xi1_bounds[1] <= self.xi1_bounds[0]:
            raise ValueError("xi1 bounds must be increasing")
        if self.xi2_bounds[1] <= self.xi2_bounds[0]:
            raise ValueError("xi2 bounds must be increasing")
        material_names = {material.name for material in self.materials}
        if len(material_names) != len(self.materials):
            raise ValueError("Material names must be unique")
        if not self.layers:
            raise ValueError("At least one solid layer is required")
        for layer in self.layers:
            if layer.thickness <= 0.0:
                raise ValueError("Layer thicknesses must be positive")
            if layer.material not in material_names:
                raise ValueError("Unknown layer material: %s" % layer.material)
        for face, values in self.face_boundary_conditions.items():
            if face not in {"xi1_L", "xi1_R", "xi2_L", "xi2_R"}:
                raise ValueError("Unknown parametric face: %s" % face)
            if len(values) != 3:
                raise ValueError("A solid face condition requires U1, U2, U3")
        if self.periodic_xi2 and (
                "xi2_L" in self.face_boundary_conditions
                or "xi2_R" in self.face_boundary_conditions):
            raise ValueError("A periodic xi2 mesh has no xi2 boundary faces")

    def _zeta_values(self):
        position = -0.5 * self.thickness
        values = [position]
        for layer in self.layers:
            values.append(position + 0.5 * layer.thickness)
            position += layer.thickness
            values.append(position)
        return tuple(values)

    @staticmethod
    def _element_keys(i0, j0, k0, periodic_count):
        i2, j2, k2 = i0 + 2, j0 + 2, k0 + 2
        i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1

        def key(i, j, k):
            if periodic_count is not None:
                j %= periodic_count
            return i, j, k

        return (
            key(i0, j0, k0), key(i2, j0, k0),
            key(i2, j2, k0), key(i0, j2, k0),
            key(i0, j0, k2), key(i2, j0, k2),
            key(i2, j2, k2), key(i0, j2, k2),
            key(i1, j0, k0), key(i2, j1, k0),
            key(i1, j2, k0), key(i0, j1, k0),
            key(i1, j0, k2), key(i2, j1, k2),
            key(i1, j2, k2), key(i0, j1, k2),
            key(i0, j0, k1), key(i2, j0, k1),
            key(i2, j2, k1), key(i0, j2, k1),
        )

    def _mesh(self):
        n1 = self.elements_xi1
        n2 = self.elements_xi2
        n3 = len(self.layers)
        periodic_count = 2 * n2 if self.periodic_xi2 else None

        used_keys = set()
        element_keys = []
        element_label = 1
        for layer_index in range(n3):
            for index1 in range(n1):
                for index2 in range(n2):
                    keys = self._element_keys(
                        2 * index1, 2 * index2, 2 * layer_index,
                        periodic_count,
                    )
                    used_keys.update(keys)
                    element_keys.append((
                        element_label, keys, index1, index2, layer_index,
                    ))
                    element_label += 1

        xi1_left, xi1_right = self.xi1_bounds
        xi2_left, xi2_right = self.xi2_bounds
        zeta_values = self._zeta_values()
        key_to_label = {}
        nodes = []
        node_parameters = {}
        for label, key in enumerate(sorted(used_keys), start=1):
            index1, index2, index3 = key
            xi1 = xi1_left + (xi1_right - xi1_left) * index1 / (2 * n1)
            xi2 = xi2_left + (xi2_right - xi2_left) * index2 / (2 * n2)
            zeta = zeta_values[index3]
            middle = tuple(float(value) for value in self.surface(xi1, xi2))
            if len(middle) != 3:
                raise ValueError("The surface function must return three coordinates")
            _, _, normal = _orthonormal_basis(self.local_basis, xi1, xi2)
            coordinates = tuple(
                middle[index] + zeta * normal[index] for index in range(3)
            )
            key_to_label[key] = label
            nodes.append((label, coordinates))
            node_parameters[label] = (xi1, xi2, zeta)

        elements = []
        for label, keys, index1, index2, layer_index in element_keys:
            connectivity = tuple(key_to_label[key] for key in keys)
            xi1 = xi1_left + (
                (xi1_right - xi1_left) * (index1 + 0.5) / n1
            )
            xi2 = xi2_left + (
                (xi2_right - xi2_left) * (index2 + 0.5) / n2
            )
            elements.append((
                label, connectivity, index1, index2, layer_index, xi1, xi2,
            ))

        edge_indices = {
            "xi1_L": (0, None),
            "xi1_R": (2 * n1, None),
            "xi2_L": (None, 0),
            "xi2_R": (None, 2 * n2),
        }
        face_nodes = {}
        for face in self.face_boundary_conditions:
            target_i, target_j = edge_indices[face]
            face_nodes[face] = sorted(
                key_to_label[key] for key in used_keys
                if (target_i is None or key[0] == target_i)
                and (target_j is None or key[1] == target_j)
            )
        return (
            nodes, node_parameters, elements, face_nodes, key_to_label,
            zeta_values,
        )

    def _node_at_zeta_index(self, xi1, xi2, index3, key_to_label):
        index1 = ParametricShellModel._parameter_index(
            xi1, self.xi1_bounds, self.elements_xi1, False, "xi1"
        )
        index2 = ParametricShellModel._parameter_index(
            xi2, self.xi2_bounds, self.elements_xi2,
            self.periodic_xi2, "xi2",
        )
        key = 2 * index1, 2 * index2, index3
        try:
            return key_to_label[key]
        except KeyError as error:
            raise ValueError(
                "The requested parametric point is not a C3D20 node"
            ) from error

    def _node_at_middle_surface(self, xi1, xi2, key_to_label, zeta_values):
        middle_index = min(
            range(len(zeta_values)), key=lambda index: abs(zeta_values[index])
        )
        tolerance = 1.0e-10 * max(1.0, self.thickness)
        if abs(zeta_values[middle_index]) > tolerance:
            raise ValueError(
                "The thickness mesh must contain a node on the middle surface"
            )
        return self._node_at_zeta_index(
            xi1, xi2, middle_index, key_to_label
        )

    def write(self, path):
        """Validate and write a complete Abaqus/Standard solid input file."""
        self._validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        (nodes, node_parameters, elements, face_nodes, key_to_label,
         zeta_values) = self._mesh()

        load_entries = []
        for load in self.point_loads:
            monitor_label = self._node_at_middle_surface(
                load.xi1, load.xi2, key_to_label, zeta_values
            )
            application_labels = (
                self._node_at_zeta_index(
                    load.xi1, load.xi2, 0, key_to_label
                ),
                self._node_at_zeta_index(
                    load.xi1, load.xi2, len(zeta_values) - 1,
                    key_to_label,
                ),
            )
            load_entries.append((load, monitor_label, application_labels))
        support_entries = []
        for support in self.minimal_supports:
            label = self._node_at_middle_surface(
                support.xi1, support.xi2, key_to_label, zeta_values
            )
            support_entries.append((support, label))

        section_groups = {}
        section_locations = {}
        for (label, _, index1, index2, layer_index, xi1, xi2) in elements:
            layer = self.layers[layer_index]
            key = (index1, index2, layer.material, layer.angle_degrees)
            section_groups.setdefault(key, []).append(label)
            section_locations[key] = (xi1, xi2)

        lines = [
            "*HEADING",
            self.description,
            "** Complete three-dimensional model; no symmetry reduction is used.",
            "** Every laminate ply occupies at least one C3D20 element.",
            "** Loads are split equally between the inner and outer surfaces.",
            "** Monitored displacements are located on the middle surface.",
            "** Generated by ShellPy's parametric Abaqus input-file tools.",
            "*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO, CONTACT=NO",
            "*PART, NAME=SOLID_SHELL",
            "*NODE",
        ]
        for label, coordinates in nodes:
            lines.append("%d, %s" % (
                label, ", ".join(_format_number(value) for value in coordinates)
            ))

        lines.append("*ELEMENT, TYPE=%s, ELSET=EALL" % self.element_type)
        for label, connectivity, *_ in elements:
            lines.append("%d, %s" % (
                label, ", ".join(str(node) for node in connectivity)
            ))

        for section_number, key in enumerate(sorted(section_groups), start=1):
            xi1, xi2 = section_locations[key]
            _, _, material, angle = key
            first, second, _ = _orthonormal_basis(
                self.local_basis, xi1, xi2
            )
            material_first, material_second = _rotate_in_plane(
                first, second, angle
            )
            set_name = "SOLID_SECTION_%d" % section_number
            orientation_name = "MATERIAL_ORIENTATION_%d" % section_number
            lines.append("*ELSET, ELSET=%s" % set_name)
            _append_labels(lines, section_groups[key])
            lines.extend([
                ("*ORIENTATION, NAME=%s, DEFINITION=COORDINATES"
                 % orientation_name),
                ", ".join(_format_number(value) for value in (
                    material_first + material_second
                )),
                ("*SOLID SECTION, ELSET=%s, MATERIAL=%s, ORIENTATION=%s"
                 % (set_name, material, orientation_name)),
                "1.",
            ])
        lines.append("*END PART")

        for material in self.materials:
            lines.extend([
                "*MATERIAL, NAME=%s" % material.name,
                "*ELASTIC, TYPE=ENGINEERING CONSTANTS",
                ", ".join(_format_number(value) for value in material.constants[:8]),
                _format_number(material.constants[8]),
            ])

        lines.extend([
            "*ASSEMBLY, NAME=ASSEMBLY",
            "*INSTANCE, NAME=SOLID_SHELL-1, PART=SOLID_SHELL",
            "*END INSTANCE",
        ])
        for face, labels in face_nodes.items():
            lines.append(
                "*NSET, NSET=FACE_%s, INSTANCE=SOLID_SHELL-1" % face.upper()
            )
            _append_labels(lines, labels)

        load_nodes = []
        for load_number, (load, monitor_label, application_labels) in enumerate(
                load_entries, start=1):
            load_nodes.append(monitor_label)
            xi1, xi2, _ = node_parameters[monitor_label]
            first, second, _ = _orthonormal_basis(
                self.local_basis, xi1, xi2
            )
            lines.extend([
                "*NSET, NSET=NODE_%d, INSTANCE=SOLID_SHELL-1" % monitor_label,
                str(monitor_label),
                "*NSET, NSET=LOAD_%d, INSTANCE=SOLID_SHELL-1" % load_number,
                ", ".join(str(label) for label in application_labels),
                "*TRANSFORM, NSET=LOAD_%d, TYPE=R" % load_number,
                ", ".join(_format_number(value) for value in first + second),
            ])
        for support, label in support_entries:
            lines.extend([
                "*NSET, NSET=%s, INSTANCE=SOLID_SHELL-1" % support.name,
                str(label),
            ])
        lines.append("*END ASSEMBLY")

        step = self.riks_step
        lines.extend([
            "*STEP, NAME=SNAP_THROUGH_RIKS, NLGEOM=YES, INC=%d"
            % step.maximum_increments,
            "*STATIC, RIKS",
            ", ".join(_format_number(value) for value in (
                step.initial_arc_length,
                step.total_arc_length,
                step.minimum_arc_length,
                step.maximum_arc_length,
                step.maximum_lpf,
            )),
            "*BOUNDARY",
        ])
        for face, values in self.face_boundary_conditions.items():
            set_name = "FACE_%s" % face.upper()
            for degree_of_freedom, value in enumerate(values, start=1):
                if value is not None:
                    lines.append("%s, %d, %d, %s" % (
                        set_name, degree_of_freedom, degree_of_freedom,
                        _format_number(value),
                    ))
        for support, _ in support_entries:
            for degree_of_freedom in support.degrees_of_freedom:
                if degree_of_freedom not in (1, 2, 3):
                    raise ValueError("Solid supports can constrain only U1, U2, U3")
                lines.append("%s, %d, %d, 0." % (
                    support.name, degree_of_freedom, degree_of_freedom
                ))

        lines.append("*CLOAD")
        for load_number, (load, _, _) in enumerate(load_entries, start=1):
            lines.append("** %s" % load.name)
            for degree_of_freedom, value in enumerate(
                    load.local_components, start=1):
                if value != 0.0:
                    lines.append("LOAD_%d, %d, %s" % (
                        load_number, degree_of_freedom,
                        _format_number(0.5 * value),
                    ))

        lines.extend([
            "*OUTPUT, FIELD, FREQUENCY=%d" % step.field_output_frequency,
            "*NODE OUTPUT",
            "U, RF, CF",
            "*ELEMENT OUTPUT, DIRECTIONS=YES",
            "S, E, LE",
            "*OUTPUT, HISTORY, FREQUENCY=1",
        ])
        for label in sorted(set(load_nodes)):
            lines.extend([
                "*NODE OUTPUT, NSET=NODE_%d" % label,
                "U, RF, CF",
            ])
        lines.append("*END STEP")

        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return SolidGenerationSummary(
            path=path,
            number_of_nodes=len(nodes),
            number_of_elements=len(elements),
            elements_through_thickness=len(self.layers),
            load_nodes=tuple(load_nodes),
        )

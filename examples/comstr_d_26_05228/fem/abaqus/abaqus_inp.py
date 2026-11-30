"""Write Abaqus input files for structured parametric shell models.

The generator follows the same geometric description used by ShellPy: a
middle surface ``r(xi1, xi2)`` and its local covariant directions. It writes a
complete S4R model without requiring Abaqus/CAE or the Abaqus Python modules.
The resulting input file can therefore be inspected before it is submitted to
Abaqus/Standard.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path


def _format_number(value):
    return "%.12g" % float(value)


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _cross(first, second):
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _scale(value, vector):
    return tuple(value * component for component in vector)


def _subtract(first, second):
    return tuple(a - b for a, b in zip(first, second))


def _unit(vector, description):
    length = math.sqrt(_dot(vector, vector))
    if length < 1.0e-12:
        raise ValueError("Zero vector in %s" % description)
    return _scale(1.0 / length, vector)


def _orthonormal_basis(basis, xi1, xi2):
    """Normalize and verify the material basis returned by a benchmark."""
    first, second, normal = basis(xi1, xi2)
    first = _unit(first, "local basis direction 1")
    second = _subtract(second, _scale(_dot(second, first), first))
    second = _unit(second, "local basis direction 2")
    calculated_normal = _unit(_cross(first, second), "local basis normal")
    supplied_normal = _unit(normal, "supplied local basis normal")
    if _dot(calculated_normal, supplied_normal) < 1.0 - 1.0e-8:
        raise ValueError("The supplied local basis is not right-handed")
    return first, second, calculated_normal


@dataclass(frozen=True)
class OrthotropicMaterial:
    """Nine Abaqus engineering constants in the documented input order."""

    name: str
    constants: tuple

    def __post_init__(self):
        if len(self.constants) != 9:
            raise ValueError("Orthotropic materials require nine constants")
        if any(value <= 0.0 for value in self.constants[:3]):
            raise ValueError("Elastic moduli must be positive")
        if any(value <= 0.0 for value in self.constants[6:]):
            raise ValueError("Shear moduli must be positive")


@dataclass(frozen=True)
class CompositePly:
    """One ply in an Abaqus composite shell section."""

    thickness: float
    material: str
    angle_degrees: float
    integration_points: int = 3


@dataclass(frozen=True)
class PointLoad:
    """A concentrated load at a mesh node, expressed in the local basis."""

    name: str
    xi1: float
    xi2: float
    local_components: tuple

    def __post_init__(self):
        if len(self.local_components) != 3:
            raise ValueError("Point loads require three local components")


@dataclass(frozen=True)
class MinimalSupport:
    """Global translational constraints used only to remove rigid motion."""

    name: str
    xi1: float
    xi2: float
    degrees_of_freedom: tuple


@dataclass(frozen=True)
class RiksStep:
    """Abaqus/Standard static Riks controls."""

    initial_arc_length: float
    total_arc_length: float
    minimum_arc_length: float
    maximum_arc_length: float
    maximum_lpf: float
    maximum_increments: int
    field_output_frequency: int = 10


@dataclass(frozen=True)
class GenerationSummary:
    """Small, testable description of a generated input file."""

    path: Path
    number_of_nodes: int
    number_of_elements: int
    load_nodes: tuple


@dataclass
class ParametricShellModel:
    """Complete structured S4R model defined on a parametric middle surface."""

    name: str
    description: str
    surface: object
    local_basis: object
    xi1_bounds: tuple
    xi2_bounds: tuple
    elements_xi1: int
    elements_xi2: int
    materials: tuple
    plies: tuple
    edge_boundary_conditions: dict
    point_loads: tuple
    riks_step: RiksStep
    minimal_supports: tuple = field(default_factory=tuple)
    periodic_xi2: bool = False
    element_type: str = "S4R"

    def _validate(self):
        if self.elements_xi1 <= 0 or self.elements_xi2 <= 0:
            raise ValueError("Element counts must be positive")
        if self.xi1_bounds[1] <= self.xi1_bounds[0]:
            raise ValueError("xi1 bounds must be increasing")
        if self.xi2_bounds[1] <= self.xi2_bounds[0]:
            raise ValueError("xi2 bounds must be increasing")
        material_names = {material.name for material in self.materials}
        if len(material_names) != len(self.materials):
            raise ValueError("Material names must be unique")
        if not self.plies:
            raise ValueError("At least one composite ply is required")
        for ply in self.plies:
            if ply.thickness <= 0.0:
                raise ValueError("Ply thickness must be positive")
            if ply.material not in material_names:
                raise ValueError("Unknown ply material: %s" % ply.material)
            if ply.integration_points < 1:
                raise ValueError("Ply integration points must be positive")
        for edge, values in self.edge_boundary_conditions.items():
            if edge not in {"xi1_L", "xi1_R", "xi2_L", "xi2_R"}:
                raise ValueError("Unknown parametric edge: %s" % edge)
            if len(values) != 6:
                raise ValueError("Each edge condition must contain six values")
        if self.periodic_xi2 and (
                "xi2_L" in self.edge_boundary_conditions
                or "xi2_R" in self.edge_boundary_conditions):
            raise ValueError("A periodic xi2 mesh has no xi2 boundary edges")

    def _mesh(self):
        n1 = self.elements_xi1
        n2 = self.elements_xi2
        number_of_xi2_nodes = n2 if self.periodic_xi2 else n2 + 1
        xi1_left, xi1_right = self.xi1_bounds
        xi2_left, xi2_right = self.xi2_bounds

        def node_label(index1, index2):
            return index1 * number_of_xi2_nodes + index2 + 1

        nodes = []
        node_parameters = {}
        for index1 in range(n1 + 1):
            xi1 = xi1_left + (xi1_right - xi1_left) * index1 / n1
            for index2 in range(number_of_xi2_nodes):
                xi2 = xi2_left + (xi2_right - xi2_left) * index2 / n2
                label = node_label(index1, index2)
                coordinates = tuple(float(value) for value in self.surface(xi1, xi2))
                if len(coordinates) != 3:
                    raise ValueError("The surface function must return three coordinates")
                nodes.append((label, coordinates))
                node_parameters[label] = (xi1, xi2)

        elements = []
        element_centers = {}
        for index1 in range(n1):
            for index2 in range(n2):
                next_index2 = ((index2 + 1) % n2 if self.periodic_xi2
                               else index2 + 1)
                label = index1 * n2 + index2 + 1
                connectivity = (
                    node_label(index1, index2),
                    node_label(index1 + 1, index2),
                    node_label(index1 + 1, next_index2),
                    node_label(index1, next_index2),
                )
                elements.append((label, connectivity))
                # Use parametric indices at a periodic seam. Averaging the
                # coordinates of the first and last nodes would put the
                # orientation on the opposite side of a closed surface.
                xi1 = xi1_left + (xi1_right - xi1_left) * (index1 + 0.5) / n1
                xi2 = xi2_left + (xi2_right - xi2_left) * (index2 + 0.5) / n2
                element_centers[label] = (xi1, xi2)

        edge_nodes = {
            "xi1_L": [node_label(0, j) for j in range(number_of_xi2_nodes)],
            "xi1_R": [node_label(n1, j) for j in range(number_of_xi2_nodes)],
        }
        if not self.periodic_xi2:
            edge_nodes.update({
                "xi2_L": [node_label(i, 0) for i in range(n1 + 1)],
                "xi2_R": [node_label(i, n2) for i in range(n1 + 1)],
            })
        return nodes, node_parameters, elements, element_centers, edge_nodes, node_label

    @staticmethod
    def _parameter_index(value, bounds, count, periodic, name):
        left, right = bounds
        span = right - left
        scaled = (value - left) * count / span
        nearest = int(round(scaled))
        tolerance = 1.0e-8 * max(1.0, abs(value), abs(span))
        represented = left + span * nearest / count
        if periodic and nearest == count and abs(value - right) <= tolerance:
            nearest = 0
            represented = left
        if abs(value - represented) > tolerance:
            raise ValueError(
                "%s=%g does not coincide with a mesh node" % (name, value)
            )
        maximum = count - 1 if periodic else count
        if nearest < 0 or nearest > maximum:
            raise ValueError("%s=%g lies outside the mesh" % (name, value))
        return nearest

    def _node_at(self, xi1, xi2, node_label):
        index1 = self._parameter_index(
            xi1, self.xi1_bounds, self.elements_xi1, False, "xi1"
        )
        index2 = self._parameter_index(
            xi2, self.xi2_bounds, self.elements_xi2,
            self.periodic_xi2, "xi2",
        )
        return node_label(index1, index2)

    def write(self, path):
        """Validate the model and write a complete Abaqus input file."""
        self._validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        (nodes, node_parameters, elements, element_centers,
         edge_nodes, node_label) = self._mesh()

        boundary_by_node = {}
        for edge, values in self.edge_boundary_conditions.items():
            for label in edge_nodes[edge]:
                constraints = boundary_by_node.setdefault(label, {})
                for degree_of_freedom, value in enumerate(values, start=1):
                    if value is None:
                        continue
                    if degree_of_freedom in constraints:
                        if abs(constraints[degree_of_freedom] - value) > 1.0e-12:
                            raise ValueError(
                                "Conflicting boundary conditions at node %d" % label
                            )
                    constraints[degree_of_freedom] = value

        load_nodes = []
        load_entries = []
        for load in self.point_loads:
            label = self._node_at(load.xi1, load.xi2, node_label)
            load_nodes.append(label)
            load_entries.append((load, label))

        support_entries = []
        for support in self.minimal_supports:
            label = self._node_at(support.xi1, support.xi2, node_label)
            support_entries.append((support, label))

        # Boundary components and concentrated loads are written in the local
        # curvilinear basis. Minimal supports remain in the global basis.
        transformed_nodes = set(boundary_by_node)
        transformed_nodes.update(load_nodes)

        lines = [
            "*HEADING",
            self.description,
            "** Complete shell model; no geometric symmetry reduction is used.",
            "** Generated by ShellPy's parametric Abaqus input-file tools.",
            "*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO, CONTACT=NO",
            "*PART, NAME=SHELL",
            "*NODE",
        ]
        for label, coordinates in nodes:
            lines.append("%d, %s" % (
                label, ", ".join(_format_number(value) for value in coordinates)
            ))

        lines.append("*ELEMENT, TYPE=%s, ELSET=EALL" % self.element_type)
        for label, connectivity in elements:
            lines.append("%d, %s" % (
                label, ", ".join(str(node) for node in connectivity)
            ))

        for label, _ in elements:
            xi1, xi2 = element_centers[label]
            first, second, _ = _orthonormal_basis(self.local_basis, xi1, xi2)
            lines.extend([
                "*ELSET, ELSET=ELEMENT_%d" % label,
                str(label),
                "*ORIENTATION, NAME=ORIENTATION_%d, DEFINITION=COORDINATES" % label,
                ", ".join(_format_number(value) for value in first + second),
                ("*SHELL SECTION, ELSET=ELEMENT_%d, COMPOSITE, "
                 "ORIENTATION=ORIENTATION_%d" % (label, label)),
            ])
            for ply in self.plies:
                lines.append("%s, %d, %s, %s" % (
                    _format_number(ply.thickness), ply.integration_points,
                    ply.material, _format_number(ply.angle_degrees),
                ))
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
            "*INSTANCE, NAME=SHELL-1, PART=SHELL",
            "*END INSTANCE",
        ])
        for label in sorted(transformed_nodes):
            xi1, xi2 = node_parameters[label]
            first, second, _ = _orthonormal_basis(self.local_basis, xi1, xi2)
            lines.extend([
                "*NSET, NSET=NODE_%d, INSTANCE=SHELL-1" % label,
                str(label),
                "*TRANSFORM, NSET=NODE_%d, TYPE=R" % label,
                ", ".join(_format_number(value) for value in first + second),
            ])
        for support, label in support_entries:
            lines.extend([
                "*NSET, NSET=%s, INSTANCE=SHELL-1" % support.name,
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
        for label in sorted(boundary_by_node):
            for degree_of_freedom, value in sorted(boundary_by_node[label].items()):
                lines.append("NODE_%d, %d, %d, %s" % (
                    label, degree_of_freedom, degree_of_freedom,
                    _format_number(value),
                ))
        for support, _ in support_entries:
            for degree_of_freedom in support.degrees_of_freedom:
                lines.append("%s, %d, %d, 0." % (
                    support.name, degree_of_freedom, degree_of_freedom
                ))

        lines.append("*CLOAD")
        for load, label in load_entries:
            lines.append("** %s" % load.name)
            for degree_of_freedom, value in enumerate(
                    load.local_components, start=1):
                if value != 0.0:
                    lines.append("NODE_%d, %d, %s" % (
                        label, degree_of_freedom, _format_number(value)
                    ))

        lines.extend([
            "*OUTPUT, FIELD, FREQUENCY=%d" % step.field_output_frequency,
            "*NODE OUTPUT",
            "U, UR, RF, CF",
            "*ELEMENT OUTPUT, DIRECTIONS=YES",
            "S, E, LE",
            "*OUTPUT, HISTORY, FREQUENCY=1",
        ])
        for label in sorted(set(load_nodes)):
            lines.extend([
                # Keep the default global output system. Abaqus/Standard
                # supports GLOBAL=NO here, but the Abaqus/CAE input-file
                # reader does not preserve that parameter when importing a
                # model. Global components also make the generated file fully
                # portable between direct analysis and CAE import workflows.
                "*NODE OUTPUT, NSET=NODE_%d" % label,
                "U, RF, CF",
            ])
        lines.append("*END STEP")

        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return GenerationSummary(
            path=path,
            number_of_nodes=len(nodes),
            number_of_elements=len(elements),
            load_nodes=tuple(load_nodes),
        )

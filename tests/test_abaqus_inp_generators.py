"""Regression tests for the complete Abaqus shell and solid generators."""

import math

import numpy as np
import pytest

from examples.composite_structures_submitted_paper.fem.abaqus.generate_clamped_laminated_cylindrical_panel_s4r import (
    create_model as create_panel_model,
)
from examples.composite_structures_submitted_paper.fem.abaqus.generate_pinched_laminated_hemisphere_with_hole_s4r import (
    create_model as create_hemisphere_model,
)
from examples.composite_structures_submitted_paper.fem.abaqus.generate_clamped_laminated_cylindrical_panel_c3d20 import (
    create_model as create_panel_solid_model,
)
from examples.composite_structures_submitted_paper.fem.abaqus.generate_pinched_laminated_hemisphere_with_hole_c3d20 import (
    create_model as create_hemisphere_solid_model,
)
from examples.composite_structures_submitted_paper.fem.abaqus.generate_clamped_semicylindrical_shell_s4r import (
    create_model as create_semicylinder_model,
)
from examples.composite_structures_submitted_paper.fem.abaqus.generate_clamped_semicylindrical_shell_c3d20 import (
    create_model as create_semicylinder_solid_model,
)


def _engineering_constant_lines(input_text):
    lines = input_text.splitlines()
    keyword = lines.index("*ELASTIC, TYPE=ENGINEERING CONSTANTS")
    return lines[keyword + 1], lines[keyword + 2]


def test_complete_cylindrical_panel_generator(tmp_path):
    output = tmp_path / "panel.inp"
    summary = create_panel_model(4, 4).write(output)
    input_text = output.read_text(encoding="ascii")

    assert summary.number_of_nodes == 25
    assert summary.number_of_elements == 16
    assert summary.load_nodes == (13,)
    assert input_text.count("*SHELL SECTION") == 16
    assert "*ELEMENT, TYPE=S4R, ELSET=EALL" in input_text
    assert "*STATIC, RIKS" in input_text
    assert "NODE_13, 3, -400" in input_text
    assert "*NODE OUTPUT, NSET=NODE_13" in input_text
    assert "GLOBAL=NO" not in input_text
    assert "no geometric symmetry reduction" in input_text

    # Every node on each curved edge is clamped in all six shell DOFs.
    assert input_text.count("NODE_1, 1, 1, 0") == 1
    assert input_text.count("NODE_5, 6, 6, 0") == 1
    assert input_text.count("NODE_21, 1, 1, 0") == 1
    assert input_text.count("NODE_25, 6, 6, 0") == 1

    first_constants, final_constant = _engineering_constant_lines(input_text)
    assert len(first_constants.split(",")) == 8
    assert math.isclose(float(final_constant), 1.26852e6)


def test_complete_periodic_hemisphere_generator(tmp_path):
    output = tmp_path / "hemisphere.inp"
    summary = create_hemisphere_model(2, 8).write(output)
    input_text = output.read_text(encoding="ascii")

    assert summary.number_of_nodes == 24
    assert summary.number_of_elements == 16
    assert summary.load_nodes == (17, 19, 21, 23)
    assert input_text.count("*SHELL SECTION") == 16
    assert "8, 8, 16, 9, 1" in input_text  # periodic seam connectivity
    assert "0.08, 3, LAMINA, 90" in input_text
    assert "NODE_17, 3, -800" in input_text
    assert "NODE_19, 3, 800" in input_text
    assert "NODE_21, 3, -800" in input_text
    assert "NODE_23, 3, 800" in input_text
    assert "*NODE OUTPUT, NSET=NODE_17" in input_text
    assert "GLOBAL=NO" not in input_text
    assert "REMOVE_RIGID_A, 1, 1, 0." in input_text
    assert "REMOVE_RIGID_B, 2, 2, 0." in input_text
    assert "REMOVE_RIGID_C, 3, 3, 0." in input_text


def test_complete_semicylindrical_shell_generator(tmp_path):
    output = tmp_path / "semicylinder.inp"
    model = create_semicylinder_model(2, 2)
    summary = model.write(output)
    input_text = output.read_text(encoding="ascii")

    assert summary.number_of_nodes == 9
    assert summary.number_of_elements == 4
    assert summary.load_nodes == (8,)
    assert input_text.count("*SHELL SECTION") == 4
    assert "*ELEMENT, TYPE=S4R, ELSET=EALL" in input_text
    assert "NODE_8, 3, -1000" in input_text
    assert "NODE_1, 1, 1, 0" in input_text
    assert "NODE_3, 6, 6, 0" in input_text
    assert "NODE_4, 2, 2, 0" in input_text
    assert "NODE_4, 6, 6, 0" in input_text
    assert "NODE_4, 1, 1, 0" not in input_text
    assert "0.002, 4, 1e-07, 0.02, 2" in input_text

    first_constants, final_constant = _engineering_constant_lines(input_text)
    constants = [
        float(value) for value in
        (first_constants + "," + final_constant).split(",")
    ]
    assert constants[:3] == pytest.approx([2.0685e7] * 3)
    assert constants[3:6] == pytest.approx([0.3] * 3)
    assert constants[6:] == pytest.approx([2.0685e7 / 2.6] * 3)


def test_complete_hemisphere_load_system_is_self_equilibrated():
    model = create_hemisphere_model(2, 8)
    resultant = [0.0, 0.0, 0.0]
    moment = [0.0, 0.0, 0.0]

    for load in model.point_loads:
        position = model.surface(load.xi1, load.xi2)
        basis = model.local_basis(load.xi1, load.xi2)
        force = [
            sum(load.local_components[j] * basis[j][i] for j in range(3))
            for i in range(3)
        ]
        for i in range(3):
            resultant[i] += force[i]
        moment[0] += position[1] * force[2] - position[2] * force[1]
        moment[1] += position[2] * force[0] - position[0] * force[2]
        moment[2] += position[0] * force[1] - position[1] * force[0]

    assert resultant == pytest.approx((0.0, 0.0, 0.0), abs=1.0e-12)
    assert moment == pytest.approx((0.0, 0.0, 0.0), abs=1.0e-12)


def test_hemisphere_shell_and_solid_load_resultants_match():
    """The solid splits each shell load over its two external face nodes."""
    shell_model = create_hemisphere_model(2, 8)
    solid_model = create_hemisphere_solid_model(2, 8)

    assert solid_model.riks_step == shell_model.riks_step
    assert len(solid_model.point_loads) == len(shell_model.point_loads) == 4
    for shell_load, solid_load in zip(
            shell_model.point_loads, solid_model.point_loads):
        assert solid_load.xi1 == pytest.approx(shell_load.xi1)
        assert solid_load.xi2 == pytest.approx(shell_load.xi2)
        assert solid_load.local_components == pytest.approx(
            shell_load.local_components
        )


def test_hemisphere_e11_is_circumferential_and_parallel_to_equator():
    """A 90-degree ply angle must rotate material direction 1 onto xi2."""
    shell_model = create_hemisphere_model(2, 8)
    solid_model = create_hemisphere_solid_model(2, 8)
    polar_angle = 0.7
    azimuthal_angle = 0.4
    meridional, circumferential, _ = solid_model.local_basis(
        polar_angle, azimuthal_angle
    )
    angle = math.radians(solid_model.layers[0].angle_degrees)
    material_e1 = (
        math.cos(angle) * np.asarray(meridional)
        + math.sin(angle) * np.asarray(circumferential)
    )

    assert shell_model.plies[0].angle_degrees == pytest.approx(90.0)
    assert all(
        layer.angle_degrees == pytest.approx(90.0)
        for layer in solid_model.layers
    )
    assert material_e1 == pytest.approx(circumferential)
    assert material_e1[2] == pytest.approx(0.0)


def test_hemisphere_loads_must_coincide_with_mesh_nodes():
    with pytest.raises(ValueError, match="multiple of 8"):
        create_hemisphere_model(2, 10)


def _assert_positive_corner_jacobians(model):
    """Check the C3D20 corner ordering, including the periodic seam."""
    nodes, _, elements, *_ = model._mesh()
    coordinates = {
        label: np.asarray(position) for label, position in nodes
    }
    for _, connectivity, *_ in elements:
        origin = coordinates[connectivity[0]]
        xi1_edge = coordinates[connectivity[1]] - origin
        xi2_edge = coordinates[connectivity[3]] - origin
        thickness_edge = coordinates[connectivity[4]] - origin
        determinant = np.dot(
            np.cross(xi1_edge, xi2_edge), thickness_edge
        )
        assert determinant > 0.0


def test_complete_cylindrical_panel_c3d20_generator(tmp_path):
    output = tmp_path / "panel_c3d20.inp"
    model = create_panel_solid_model(2, 2)
    summary = model.write(output)
    input_text = output.read_text(encoding="ascii")

    assert summary.number_of_nodes == 261
    assert summary.number_of_elements == 32
    assert summary.elements_through_thickness == 8
    assert summary.load_nodes == (131,)
    assert [layer.thickness for layer in model.layers] == pytest.approx(
        [0.005] * 8
    )
    assert "*ELEMENT, TYPE=C3D20, ELSET=EALL" in input_text
    assert input_text.count("*SOLID SECTION") == 8
    assert input_text.count("*ORIENTATION") == 8
    assert "LOAD_1, 3, -200" in input_text
    assert "*NODE OUTPUT, NSET=NODE_131" in input_text
    assert "FACE_XI2_L, 3, 3, 0" in input_text
    assert "FACE_XI2_L, 4" not in input_text
    assert "*STATIC, RIKS" in input_text
    _assert_positive_corner_jacobians(model)


def test_complete_periodic_hemisphere_c3d20_generator(tmp_path):
    output = tmp_path / "hemisphere_c3d20.inp"
    model = create_hemisphere_solid_model(
        2, 8, elements_through_thickness=2
    )
    summary = model.write(output)
    input_text = output.read_text(encoding="ascii")

    assert summary.number_of_nodes == 240
    assert summary.number_of_elements == 32
    assert summary.elements_through_thickness == 2
    assert summary.load_nodes == (179, 195, 211, 227)
    assert [layer.thickness for layer in model.layers] == pytest.approx(
        [0.04, 0.04]
    )
    assert input_text.count("*SOLID SECTION") == 16
    assert "8, 57, 145, 89, 1," in input_text  # periodic seam connectivity
    assert input_text.count(", 3, -400") == 2
    assert input_text.count(", 3, 400") == 2
    assert "*NODE OUTPUT, NSET=NODE_179" in input_text
    assert "REMOVE_RIGID_A, 1, 1, 0." in input_text
    assert "REMOVE_RIGID_B, 2, 2, 0." in input_text
    assert "REMOVE_RIGID_C, 3, 3, 0." in input_text
    _assert_positive_corner_jacobians(model)


def test_complete_semicylindrical_shell_c3d20_generator(tmp_path):
    output = tmp_path / "semicylinder_c3d20.inp"
    model = create_semicylinder_solid_model(2, 2, 2)
    summary = model.write(output)
    input_text = output.read_text(encoding="ascii")

    assert summary.number_of_nodes == 81
    assert summary.number_of_elements == 8
    assert summary.elements_through_thickness == 2
    assert summary.load_nodes == (71,)
    assert [layer.thickness for layer in model.layers] == pytest.approx(
        [0.015, 0.015]
    )
    assert "*ELEMENT, TYPE=C3D20, ELSET=EALL" in input_text
    assert input_text.count("*SOLID SECTION") == 4
    assert "LOAD_1, 3, -500" in input_text
    assert "*NODE OUTPUT, NSET=NODE_71" in input_text
    assert "FACE_XI1_L, 1, 1, 0" in input_text
    assert "FACE_XI1_L, 3, 3, 0" in input_text
    assert "FACE_XI2_L, 3, 3, 0" in input_text
    assert "FACE_XI2_R, 3, 3, 0" in input_text
    assert "FACE_XI2_L, 4" not in input_text
    assert "0.002, 4, 1e-07, 0.02, 2" in input_text
    _assert_positive_corner_jacobians(model)


def test_semicylinder_shell_and_solid_loads_match():
    shell_model = create_semicylinder_model(2, 2)
    solid_model = create_semicylinder_solid_model(2, 2, 2)

    assert solid_model.riks_step == shell_model.riks_step
    assert len(solid_model.point_loads) == len(shell_model.point_loads) == 1
    assert solid_model.point_loads[0] == shell_model.point_loads[0]


def test_default_abaqus_meshes_match_the_documented_run_resolutions():
    panel = create_panel_solid_model()
    hemisphere = create_hemisphere_solid_model()
    hemisphere_shell = create_hemisphere_model()
    semicylinder = create_semicylinder_solid_model()

    assert (panel.elements_xi1, panel.elements_xi2, len(panel.layers)) == (
        20, 20, 8
    )
    assert (
        hemisphere.elements_xi1,
        hemisphere.elements_xi2,
        len(hemisphere.layers),
    ) == (32, 128, 3)
    assert (
        hemisphere_shell.elements_xi1,
        hemisphere_shell.elements_xi2,
    ) == (96, 384)
    assert (
        semicylinder.elements_xi1,
        semicylinder.elements_xi2,
        len(semicylinder.layers),
    ) == (16, 16, 2)


def test_single_ply_solid_requires_two_thickness_elements():
    with pytest.raises(ValueError, match="at least two"):
        create_hemisphere_solid_model(2, 8, elements_through_thickness=1)
    with pytest.raises(ValueError, match="at least two"):
        create_semicylinder_solid_model(2, 2, elements_through_thickness=1)


def test_semicylinder_load_must_coincide_with_a_mesh_node():
    with pytest.raises(ValueError, match="must be even"):
        create_semicylinder_model(2, 3)
    with pytest.raises(ValueError, match="must be even"):
        create_semicylinder_solid_model(2, 3)


def test_c3d20r_can_be_selected_explicitly(tmp_path):
    output = tmp_path / "panel_c3d20r.inp"
    create_panel_solid_model(2, 2, element_type="C3D20R").write(output)
    assert "*ELEMENT, TYPE=C3D20R, ELSET=EALL" in output.read_text(
        encoding="ascii"
    )

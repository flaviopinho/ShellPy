"""Regression tests for manuscript reference and postprocessing organization."""

import json
from pathlib import Path

import numpy as np

from examples.composite_structures_submitted_paper.postprocessing.comparison_plotting import (
    curve_from_jsonl,
)
from examples.composite_structures_submitted_paper.postprocessing.semicylindrical_shell_reference_curves import (
    load_clamped_semicylindrical_shell_reference_curves,
)


ANALYSIS_DIRECTORY = (
    Path(__file__).parents[1] / "examples" / "composite_structures_submitted_paper"
)
REFERENCE_DIRECTORY = ANALYSIS_DIRECTORY / "references"
POSTPROCESSING_DIRECTORY = ANALYSIS_DIRECTORY / "postprocessing"


def test_every_manuscript_case_has_a_postprocessor():
    expected = {
        "plot_asymmetric_cross_ply_plate_strip.py",
        "plot_clamped_hinged_circular_arch.py",
        "plot_clamped_laminated_cylindrical_panel.py",
        "plot_pinched_laminated_hemisphere_with_hole.py",
        "plot_clamped_semicylindrical_shell.py",
    }
    assert expected <= {
        path.name for path in POSTPROCESSING_DIRECTORY.glob("plot_*.py")
    }


def test_published_reference_names_include_authors_and_year():
    assert (
        REFERENCE_DIRECTORY /
        "asymmetric_cross_ply_plate_strip_kreja_schmidt_2006.txt"
    ).is_file()
    assert (
        REFERENCE_DIRECTORY /
        "clamped_hinged_circular_arch_kreja_schmidt_2006.csv"
    ).is_file()
    assert not (
        REFERENCE_DIRECTORY /
        "asymmetric_cross_ply_plate_strip_digitized_curve.txt"
    ).exists()
    assert not (
        REFERENCE_DIRECTORY /
        "clamped_hinged_circular_arch_digitized_curve.csv"
    ).exists()


def test_imported_panel_s4r_path_is_complete_and_unscaled():
    path = (
        REFERENCE_DIRECTORY / "abaqus" /
        "clamped_laminated_cylindrical_panel_abaqus_s4r.txt"
    )
    data = np.loadtxt(path)

    assert data.shape == (1399, 2)
    np.testing.assert_allclose(data[0], (0.0, 0.0))
    np.testing.assert_allclose(data[-1], (2.631922483, 441.3422108))


def test_semicylinder_reference_paths_are_loaded_without_scaling():
    published_s4r, c3d20 = (
        load_clamped_semicylindrical_shell_reference_curves()
    )

    assert published_s4r.label == "Sze, Liu, and Lo (2004), Abaqus S4R"
    assert c3d20.label == "Abaqus C3D20 (this work)"
    assert c3d20.x.size == 1715
    np.testing.assert_allclose((c3d20.x[0], c3d20.y[0]), (0.0, 0.0))
    np.testing.assert_allclose(
        (c3d20.x[-1], c3d20.y[-1]), (1.67017591, 2.000447035)
    )


def test_jsonl_postprocessing_reads_only_observable_pairs(tmp_path):
    path = tmp_path / "result.jsonl"
    records = [
        {"state": [100.0, 200.0], "output": [1.0, 2.0], "labels": ["u", "P"]},
        {"state": [300.0, 400.0], "output": [3.0, 4.0], "labels": ["u", "P"]},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    curve = curve_from_jsonl(path, label="ShellPy", color="blue")

    np.testing.assert_allclose(curve.x, (1.0, 3.0))
    np.testing.assert_allclose(curve.y, (2.0, 4.0))

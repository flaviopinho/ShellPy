"""Regression tests for the shared nonlinear-analysis visualization."""
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from shellpy.continuationpy.continuation import Continuation
from shellpy.continuationpy.continuation2 import Continuation2
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


class _FlatGeometry:
    def reciprocal_base(self, xi1, xi2):
        basis = np.zeros((3, 3) + xi1.shape)
        basis[0, 0] = 1
        basis[1, 1] = 1
        basis[2, 2] = 1
        return basis

    def __call__(self, xi1, xi2):
        coordinates = np.stack((xi1, xi2, np.sin(xi1)), axis=0)
        return coordinates[:, np.newaxis]


def test_all_nonlinear_examples_use_the_shared_plotter():
    examples = Path(__file__).parents[1] / "examples" / "composite_structures_submitted_paper"
    for script in examples.glob("*.py"):
        source = script.read_text(encoding="utf-8")
        assert "NonlinearAnalysisPlotter" in source, script.name
        assert "def plot_shell" not in source, script.name


def test_all_main_nonlinear_examples_default_to_physical_deformation_scale():
    """Normalized equilibrium coordinates must not scale the 3D geometry."""
    examples = Path(__file__).parents[1] / "examples" / "composite_structures_submitted_paper"
    for script in examples.glob("*_jax.py"):
        source = script.read_text(encoding="utf-8")
        assert "DEFORMATION_SCALE = 1.0" in source, script.name
        assert "displacement_scale=10" not in source, script.name


def test_nonlinear_plotter_reuses_branch_artist_and_deformation_axes(monkeypatch):
    plt.close(1)
    monkeypatch.setattr(plt, "pause", lambda *_: None)
    shell = SimpleNamespace(
        mid_surface_domain=SimpleNamespace(edges={"xi1": (0, 1), "xi2": (0, 1)}),
        mid_surface_geometry=_FlatGeometry(),
        thickness=lambda *_: 1,
        displacement_expansion=lambda u, xi1, xi2: np.zeros((3,) + xi1.shape),
    )

    plotter = NonlinearAnalysisPlotter(
        "u", "P", reference=ReferenceCurve(np.array([0, 1]), np.array([0, 1])),
        shell=shell, grid_shape=(4, 4),
    )
    plotter.update("Branch1", 0.2, 0.3, state=np.array([0.0, 0.3]))
    computed_line = plotter._branches["Branch1"]["line"]
    first_surface = plotter.surface_axes.collections[0]
    plotter.update("Branch1", 0.4, 0.5, state=np.array([1.0, 0.5]))

    np.testing.assert_allclose(computed_line.get_xdata(), [0.2, 0.4])
    np.testing.assert_allclose(computed_line.get_ydata(), [0.3, 0.5])
    assert len(plotter.diagram_axes.lines) == 2  # reference and one branch
    assert plotter.surface_axes.name == "3d"
    assert plotter.surface_axes.collections[0] is not first_surface
    plt.close(plotter.figure)


def test_nonlinear_plotter_accepts_multiple_reference_curves(monkeypatch):
    plt.close(1)
    monkeypatch.setattr(plt, "pause", lambda *_: None)
    references = [
        ReferenceCurve(np.array([0, 1]), np.array([0, 1]), label="A"),
        ReferenceCurve(
            np.array([0, 1]), np.array([1, 2]), label="B",
            marker="s", linestyle=":",
        ),
    ]

    plotter = NonlinearAnalysisPlotter("u", "P", reference=references)

    assert [line.get_label() for line in plotter.diagram_axes.lines] == ["A", "B"]
    assert plotter.diagram_axes.lines[1].get_marker() == "s"
    plt.close(plotter.figure)


def test_nonlinear_plotter_restores_a_saved_branch_in_one_draw(monkeypatch):
    plt.close(1)
    monkeypatch.setattr(plt, "pause", lambda *_: None)
    plotter = NonlinearAnalysisPlotter("u", "P")

    plotter.set_branch("Branch1", [0.0, 0.2, 0.4], [0.0, 1.0, 2.0])

    line = plotter._branches["Branch1"]["line"]
    np.testing.assert_allclose(line.get_xdata(), [0.0, 0.2, 0.4])
    np.testing.assert_allclose(line.get_ydata(), [0.0, 1.0, 2.0])
    plt.close(plotter.figure)


def test_nonlinear_plotter_can_draw_initial_shell_before_continuation(monkeypatch):
    """The GUI must not remain empty while JAX compiles the first model."""
    plt.close(1)
    monkeypatch.setattr(plt, "pause", lambda *_: None)
    shell = SimpleNamespace(
        mid_surface_domain=SimpleNamespace(
            edges={"xi1": (0, 1), "xi2": (0, 1)}
        ),
        mid_surface_geometry=_FlatGeometry(),
        thickness=lambda *_: 1,
        displacement_expansion=lambda u, xi1, xi2: np.zeros(
            (3,) + xi1.shape
        ),
    )
    plotter = NonlinearAnalysisPlotter("u", "P", shell=shell,
                                       grid_shape=(4, 4))

    plotter.set_branch("Branch1", [0.0], [0.0], state=np.zeros(2))
    plotter.refresh()

    np.testing.assert_allclose(
        plotter._branches["Branch1"]["line"].get_xdata(), [0.0]
    )
    assert len(plotter.surface_axes.collections) == 1
    assert plotter.displacement_scale == 1.0
    assert plotter.surface_axes.get_title() == "Deformed shape (scale 1:1)"
    plt.close(plotter.figure)


def test_continuation_overlays_a_continuous_branch_on_reference_curve(monkeypatch):
    plt.close(1)
    monkeypatch.setattr(plt, "pause", lambda *_: None)
    continuation = Continuation({
        "output_function": lambda u: (u[0], u[1], "u", "P"),
    })

    # Reproduce the two-panel layout used by the nonlinear examples.
    figure = continuation.fig
    figure.clf()
    reference_axes = figure.add_subplot(1, 2, 1)
    figure.add_subplot(1, 2, 2, projection="3d")
    reference_axes.plot([0, 1], [0, 1], color="red", label="referência")

    continuation.save_results("Branch1", np.array([0.2, 0.3]), np.ones(2), -1, "PR")
    continuation.save_results("Branch1", np.array([0.4, 0.5]), np.ones(2), -1, "PR")

    computed_line = continuation._branch_lines["Branch1"]
    np.testing.assert_allclose(computed_line.get_xdata(), [0.2, 0.4])
    np.testing.assert_allclose(computed_line.get_ydata(), [0.3, 0.5])
    assert computed_line.axes is reference_axes
    blue_points = [
        plotted_line for plotted_line in reference_axes.lines
        if plotted_line.get_marker() == "o" and plotted_line.get_color() == "blue"
    ]
    assert len(blue_points) == 2
    assert figure.axes[1].name == "3d"
    plt.close(figure)


def test_continuation2_persists_output_and_uses_supplied_diagram_axes(monkeypatch):
    plt.close(1)
    monkeypatch.setattr(plt, "pause", lambda *_: None)
    figure = plt.figure(1)
    diagram_axes = figure.add_subplot(1, 2, 1)
    figure.add_subplot(1, 2, 2, projection="3d")
    diagram_axes.plot([0, 1], [0, 1], color="red", label="reference")

    callback_calls = []
    continuation = Continuation2({
        "figure": figure,
        "diagram_axes": diagram_axes,
        "regular_point_color": "blue",
        "branch_line_color": "blue",
        "output_function": lambda u: (
            callback_calls.append(u.copy()) or u[0], u[1], "u", "P"
        ),
    })
    # Persistence callbacks are active even in a non-animated batch run.
    continuation.save_results("Branch1", np.array([0.2, 0.3]), np.ones(2), -1, "PR", 1)
    assert len(callback_calls) == 1
    assert continuation.branches["Branch1"][0]["output"] == (0.2, 0.3)

    continuation.parameters["plot_real_time"] = True
    continuation.save_results("Branch1", np.array([0.4, 0.5]), np.ones(2), -1, "PR", 2)
    line = continuation._branch_lines["Branch1"]
    np.testing.assert_allclose(line.get_xdata(), [0.2, 0.4])
    np.testing.assert_allclose(line.get_ydata(), [0.3, 0.5])
    assert line.axes is diagram_axes
    assert line.get_color() == "blue"
    blue_points = [artist for artist in diagram_axes.lines
                   if artist.get_marker() == "o" and artist.get_color() == "blue"]
    assert len(blue_points) == 1
    assert plt.isinteractive()
    plt.ioff()
    assert figure.axes[1].name == "3d"
    plt.close(figure)


def test_continuation_does_not_accept_a_failed_corrector():
    continuation = Continuation({
        "residue": lambda state, *args: np.array([1.0]),
        "jacobian": lambda state, *args: np.array([[1.0, 0.0]]),
        "stability_check": lambda state, jacobian, model: (-1.0, "PR"),
        "boundary": np.array([[-10.0, 10.0], [-10.0, 10.0]]),
    })
    continuation.parameters.update({"cont_max": 1, "i_max": 1, "tol1": 0.0,
                                    "tol2": 0.0})

    continuation.continue_branch(
        np.zeros(2), np.array([0.0, 1.0]), 1, "failed"
    )

    assert "failed" not in continuation.branches


def test_continuation2_services_plot_events_during_failed_corrections():
    class Plotter:
        figure = None

        def __init__(self):
            self.event_calls = 0

        def process_events(self):
            self.event_calls += 1

    plotter = Plotter()
    continuation = Continuation2({
        "residue": lambda state, model: np.array([1.0]),
        "jacobian": lambda state, model: np.array([[1.0, 0.0]]),
        "stability_check": lambda state, jacobian, model: (-1.0, "PR"),
        "boundary": np.array([[-10.0, 10.0], [-10.0, 10.0]]),
        "plotter": plotter,
        "gui_event_interval": 0.0,
    })
    continuation.parameters.update({
        "plot_real_time": True,
        "cont_max": 1,
        "i_max": 1,
        "h0": 0.1,
        "h_min": 0.06,
        "tol1": 0.0,
        "tol2": 0.0,
    })

    continuation.continue_branch(
        np.zeros(2), np.array([0.0, 1.0]), 1.0, "failed"
    )

    assert plotter.event_calls >= 4

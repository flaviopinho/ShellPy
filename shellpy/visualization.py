"""Reusable Matplotlib tools for shell and nonlinear-path visualization."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ReferenceCurve:
    """A named equilibrium path used to validate a computed branch."""

    x: np.ndarray
    y: np.ndarray
    label: str = "Reference"
    color: str = "red"
    linestyle: str = "-"
    marker: str | None = None
    markersize: float = 4.0

    @classmethod
    def from_file(cls, path, *, delimiter=None, x_column=0, y_column=1,
                  x_scale=1.0, y_scale=1.0, label="Reference", color="red",
                  linestyle="-", marker=None, markersize=4.0, skiprows=0):
        """Load a two-column reference curve with optional unit conversions."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Reference curve not found: {path}")
        data = np.loadtxt(path, delimiter=delimiter, skiprows=skiprows)
        if data.ndim != 2 or data.shape[1] <= max(x_column, y_column):
            raise ValueError(f"Reference curve must contain the requested columns: {path}")
        return cls(
            x=np.asarray(data[:, x_column] * x_scale, dtype=float),
            y=np.asarray(data[:, y_column] * y_scale, dtype=float),
            label=label,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=markersize,
        )


class NonlinearAnalysisPlotter:
    """Display a nonlinear equilibrium branch and an optional shell deformation.

    Parameters
    ----------
    x_label, y_label:
        Labels returned by the example's output function.
    reference:
        Optional :class:`ReferenceCurve`, or sequence of reference curves,
        shown before the analysis starts.
    shell:
        Optional shell whose first three displacement fields are rendered in a
        persistent 3D subplot. Continuation states are expected to store the
        load parameter in the last entry.
    update_interval:
        Update the window and deformation every N accepted continuation points.
    displacement_scale:
        Visual multiplier applied to the physical displacement components.
        The default ``1.0`` draws the deformation at its true geometric scale.
    """

    def __init__(self, x_label, y_label, *, reference=None, shell=None,
                 grid_shape=(30, 30), displacement_scale=1.0,
                 update_interval=1, figure_number=1, branch_color="blue",
                 title="Equilibrium path"):
        if update_interval < 1:
            raise ValueError("update_interval must be at least one")
        if not np.isfinite(displacement_scale) or displacement_scale <= 0.0:
            raise ValueError("displacement_scale must be a positive finite number")
        self.shell = shell
        self.grid_shape = grid_shape
        self.displacement_scale = displacement_scale
        self.update_interval = update_interval
        self.branch_color = branch_color
        self._branches = {}
        self._special_points = []

        plt.ion()
        self.figure = plt.figure(figure_number, figsize=(12, 5) if shell else (7, 5))
        self.figure.clf()
        if shell is None:
            self.diagram_axes = self.figure.add_subplot(1, 1, 1)
            self.surface_axes = None
        else:
            self.diagram_axes = self.figure.add_subplot(1, 2, 1)
            self.surface_axes = self.figure.add_subplot(1, 2, 2, projection="3d")

        if reference is None:
            references = []
        elif isinstance(reference, ReferenceCurve):
            references = [reference]
        else:
            references = list(reference)

        for curve in references:
            if not isinstance(curve, ReferenceCurve):
                raise TypeError("reference entries must be ReferenceCurve objects")
            self.diagram_axes.plot(
                curve.x, curve.y, color=curve.color,
                linestyle=curve.linestyle, marker=curve.marker,
                markersize=curve.markersize, linewidth=1.5,
                label=curve.label,
            )
        self.diagram_axes.set_title(title)
        self.diagram_axes.set_xlabel(x_label)
        self.diagram_axes.set_ylabel(y_label)
        self.diagram_axes.grid(True)
        if references:
            self.diagram_axes.legend()
        self.figure.tight_layout()
        self.figure.show()
        self._draw()

    def update(self, branch_name, x, y, *, state=None, point_type="PR",
               stability=None, point_index=None):
        """Append one accepted point and refresh the configured artists."""
        branch = self._branches.get(branch_name)
        if branch is None:
            line, = self.diagram_axes.plot(
                [], [], color=self.branch_color, marker="o", markersize=4,
                linewidth=1.25, label=f"{branch_name} (computed)",
            )
            branch = {"x": [], "y": [], "line": line}
            self._branches[branch_name] = branch
            self.diagram_axes.legend()
        branch["x"].append(float(np.asarray(x)))
        branch["y"].append(float(np.asarray(y)))
        branch["line"].set_data(branch["x"], branch["y"])

        if point_type != "PR":
            special, = self.diagram_axes.plot(
                [x], [y], marker="s", color="black", markersize=6,
                linestyle="None", label=point_type,
            )
            self._special_points.append(special)
            self.diagram_axes.annotate(point_type, (x, y))

        self.diagram_axes.relim()
        self.diagram_axes.autoscale_view()
        index = len(branch["x"]) if point_index is None else point_index
        if index < 0 or index % self.update_interval == 0:
            if self.shell is not None and state is not None:
                update_deformed_shell(
                    self.shell, np.asarray(state)[:-1], self.surface_axes,
                    displacement_scale=self.displacement_scale,
                    grid_shape=self.grid_shape,
                )
            self._draw()

    def set_branch(self, branch_name, x, y, *, state=None):
        """Load a saved branch efficiently and draw only its final state.

        This is intended for resumed analyses. It avoids replaying every 3D
        deformation while still restoring the complete equilibrium path.
        """
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        if x.size != y.size:
            raise ValueError("x and y must contain the same number of points")
        if x.size == 0:
            return

        branch = self._branches.get(branch_name)
        if branch is None:
            line, = self.diagram_axes.plot(
                [], [], color=self.branch_color, marker="o", markersize=4,
                linewidth=1.25, label=f"{branch_name} (computed)",
            )
            branch = {"x": [], "y": [], "line": line}
            self._branches[branch_name] = branch
        branch["x"] = x.tolist()
        branch["y"] = y.tolist()
        branch["line"].set_data(branch["x"], branch["y"])
        self.diagram_axes.relim()
        self.diagram_axes.autoscale_view()
        self.diagram_axes.legend()
        if self.shell is not None and state is not None:
            update_deformed_shell(
                self.shell, np.asarray(state)[:-1], self.surface_axes,
                displacement_scale=self.displacement_scale,
                grid_shape=self.grid_shape,
            )
        self._draw()

    def _draw(self):
        self.figure.canvas.draw()
        self.figure.canvas.flush_events()
        plt.pause(0.001)

    def process_events(self):
        """Keep the GUI responsive without redrawing the current artists.

        Nonlinear iterations may spend a long time between accepted points.
        Processing the backend event queue during those iterations lets the
        user move, resize, or close the window without paying for another 3D
        surface rendering.
        """
        if not plt.fignum_exists(self.figure.number):
            return False
        try:
            self.figure.canvas.flush_events()
        except (NotImplementedError, RuntimeError):
            return False
        return True

    def refresh(self):
        """Process pending GUI events without adding an equilibrium point."""
        self._draw()

    def show(self, block=True):
        """Keep the final figure visible after continuation finishes."""
        if block:
            plt.ioff()
        plt.show(block=block)


def prepare_continuation_figure(reference_x, reference_y, *, reference_label,
                                reference_color="black", figure_number=1):
    """Create the equilibrium diagram and 3D deformation axes once."""
    plt.ion()
    figure = plt.figure(figure_number, figsize=(12, 5))
    figure.clf()
    diagram_axes = figure.add_subplot(1, 2, 1)
    surface_axes = figure.add_subplot(1, 2, 2, projection="3d")

    diagram_axes.plot(reference_x, reference_y, color=reference_color,
                      linewidth=1.5, label=reference_label)
    diagram_axes.set_title("Equilibrium path")
    diagram_axes.grid(True)
    diagram_axes.legend()
    figure.tight_layout()

    plt.show(block=False)
    figure.canvas.draw()
    figure.canvas.flush_events()
    plt.pause(0.05)
    return figure, diagram_axes, surface_axes


def update_deformed_shell(shell, coefficients, axes, *, displacement_scale=1.0,
                          grid_shape=(30, 30)):
    """Redraw a shell deformation on an existing three-dimensional axes."""
    xi1 = np.linspace(*shell.mid_surface_domain.edges["xi1"], grid_shape[0])
    xi2 = np.linspace(*shell.mid_surface_domain.edges["xi2"], grid_shape[1])
    coordinate1, coordinate2 = np.meshgrid(xi1, xi2, indexing="ij")

    reciprocal_base = shell.mid_surface_geometry.reciprocal_base(
        coordinate1, coordinate2
    )
    local_displacement = (
        shell.displacement_expansion(coefficients, coordinate1, coordinate2)
        * displacement_scale
    )
    displacement = sum(
        reciprocal_base[index] * local_displacement[index]
        for index in range(3)
    )
    position = shell.mid_surface_geometry(coordinate1, coordinate2)

    axes.clear()
    color_map = plt.cm.ScalarMappable(cmap="jet")
    axes.plot_surface(
        position[0, 0] + displacement[0],
        position[1, 0] + displacement[1],
        position[2, 0] + displacement[2],
        facecolors=color_map.to_rgba(displacement[2]),
        edgecolor="black",
        linewidth=0.1,
    )
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    axes.set_zlabel("z")
    if np.isclose(displacement_scale, 1.0):
        axes.set_title("Deformed shape (scale 1:1)")
    else:
        axes.set_title(f"Deformed shape (displacement x{displacement_scale:g})")
    axes.set_box_aspect([
        upper - lower
        for lower, upper in (
            getattr(axes, f"get_{axis}lim")() for axis in "xyz"
        )
    ])

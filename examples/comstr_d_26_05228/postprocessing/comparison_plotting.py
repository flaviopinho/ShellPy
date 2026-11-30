"""Shared utilities for publication-style nonlinear comparison figures."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np

from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


ANALYSIS_DIRECTORY = Path(__file__).parents[1]
REFERENCE_DIRECTORY = ANALYSIS_DIRECTORY / "references"
ABAQUS_DIRECTORY = REFERENCE_DIRECTORY / "abaqus"
RESULTS_DIRECTORY = ANALYSIS_DIRECTORY / "results"
FIGURE_DIRECTORY = Path(__file__).with_name("generated")


def curve_from_jsonl(path, *, label, color, linestyle="-", marker=None,
                     markersize=4.0):
    """Read observable pairs saved by :class:`ResultsWriter`."""
    path = Path(path)
    coordinates = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                output = np.asarray(json.loads(line)["output"], dtype=float)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid continuation output at {path}:{line_number}"
                ) from error
            if output.shape != (2,) or not np.all(np.isfinite(output)):
                raise ValueError(
                    f"Invalid continuation output at {path}:{line_number}"
                )
            coordinates.append(output)
    if not coordinates:
        raise ValueError(f"No continuation outputs found in {path}")
    data = np.vstack(coordinates)
    return ReferenceCurve(
        data[:, 0], data[:, 1], label=label, color=color,
        linestyle=linestyle, marker=marker, markersize=markersize,
    )


def curve_from_decimal_comma_pairs(path, *, label, color,
                                   linestyle="-", marker=None,
                                   markersize=4.0):
    """Read ``decimal-comma, decimal-comma`` coordinate pairs."""
    coordinates = []
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.strip().split(", ")
            if len(fields) != 2:
                raise ValueError(f"Invalid coordinate at {path}:{line_number}")
            coordinates.append([
                float(value.replace(",", ".")) for value in fields
            ])
    data = np.asarray(coordinates)
    return ReferenceCurve(
        data[:, 0], data[:, 1], label=label, color=color,
        linestyle=linestyle, marker=marker, markersize=markersize,
    )


def append_optional_text_curve(curves, path, **curve_options):
    """Append a two-column ShellPy result when the analysis has been run."""
    path = Path(path)
    if not path.is_file():
        print(f"Skipping missing ShellPy result: {path.name}")
        return False
    curves.append(ReferenceCurve.from_file(path, **curve_options))
    return True


def append_optional_jsonl_curve(curves, path, **curve_options):
    """Append a recoverable ShellPy JSONL result when it exists."""
    path = Path(path)
    if not path.is_file():
        print(f"Skipping missing ShellPy result: {path.name}")
        return False
    curves.append(curve_from_jsonl(path, **curve_options))
    return True


def add_output_arguments(parser, filename):
    """Add consistent output and display options to a postprocessor."""
    parser.add_argument(
        "--output", type=Path, default=FIGURE_DIRECTORY / filename,
        help="PNG, PDF, or SVG figure written after loading the curves",
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="save the figure without opening an interactive window",
    )


def render_comparison(x_label, y_label, title, curves, output, show=True):
    """Create, save, and optionally display a comparison figure."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="FigureCanvasAgg is non-interactive"
        )
        plotter = NonlinearAnalysisPlotter(
            x_label, y_label, reference=curves, title=title,
        )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plotter.figure.savefig(output, dpi=220, bbox_inches="tight")
    print(f"Saved comparison figure: {output}")
    if show:
        plotter.show()
    else:
        plt.close(plotter.figure)
    return output

"""Durable, append-only storage for continuation examples.

Each line is an independent JSON record.  This keeps a long nonlinear run
recoverable even when it is interrupted before the branch is complete.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np


class ResultsWriter:
    """Append continuation states and observable values to a JSON Lines file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.resumed = self.path.is_file() and self.path.stat().st_size > 0

    @classmethod
    def from_script(cls, script_path, tags=(), output_directory=None):
        """Build a stable result path from an example filename and run tags."""
        script = Path(script_path).resolve()
        directory = Path(output_directory) if output_directory else script.parent / "results"
        suffix = "__" + "_".join(cls._safe_tag(tag) for tag in tags) if tags else ""
        return cls(directory / f"{script.stem}{suffix}.jsonl")

    @staticmethod
    def _safe_tag(value):
        text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-.")
        return text or "value"

    def wrap_output(self, output_function):
        """Return an output callback that also persists its input state."""
        def output_and_save(state, *args, **kwargs):
            output = output_function(state, *args, **kwargs)
            if len(output) != 4:
                raise ValueError("An output function must return x, y, x_label, y_label")
            record = {
                "state": np.asarray(state, dtype=float).ravel().tolist(),
                "output": [float(np.asarray(output[0])), float(np.asarray(output[1]))],
                "labels": [str(output[2]), str(output[3])],
            }
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.resumed = True
            return output

        return output_and_save

    @staticmethod
    def _load_records(path):
        path = Path(path)
        if not path.exists():
            return []
        records = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    state = np.asarray(record["state"], dtype=float)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid continuation record at {path}:{line_number}"
                    ) from error
                if state.ndim != 1 or not np.all(np.isfinite(state)):
                    raise ValueError(f"Invalid state vector at {path}:{line_number}")
                records.append(state)
        return records

    @classmethod
    def load_state_vectors(cls, path):
        """Load every state vector saved in *path*."""
        return cls._load_records(path)

    @classmethod
    def load_last_state_vectors(cls, path, n_last=2):
        """Load at most the last *n_last* state vectors."""
        if n_last < 0:
            raise ValueError("n_last must be non-negative")
        if n_last == 0:
            return []
        return cls._load_records(path)[-n_last:]

    @classmethod
    def export_equilibrium_path(cls, path, output_path=None):
        """Export saved observable pairs to a two-column text file.

        The JSONL file remains the recoverable record containing every state
        vector.  The text export is intended for plotting and comparison.
        """
        path = Path(path)
        output_path = (
            Path(output_path) if output_path is not None
            else path.with_suffix(".txt")
        )
        outputs = []
        labels = None
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    output = np.asarray(record["output"], dtype=float)
                    record_labels = tuple(str(value) for value in record["labels"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid continuation output at {path}:{line_number}"
                    ) from error
                if output.shape != (2,) or not np.all(np.isfinite(output)):
                    raise ValueError(
                        f"Invalid continuation output at {path}:{line_number}"
                    )
                if len(record_labels) != 2:
                    raise ValueError(
                        f"Invalid continuation labels at {path}:{line_number}"
                    )
                if labels is None:
                    labels = record_labels
                elif record_labels != labels:
                    raise ValueError(f"Inconsistent output labels in {path}")
                outputs.append(output)

        if not outputs:
            raise ValueError(f"No continuation outputs found in {path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            output_path, np.vstack(outputs),
            header=" | ".join(labels), comments="# ",
        )
        return output_path

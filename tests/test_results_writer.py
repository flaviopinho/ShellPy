import json

import numpy as np
import pytest

from shellpy.utils.results_writer import ResultsWriter


def test_results_writer_round_trip_and_resume(tmp_path):
    writer = ResultsWriter(tmp_path / "branch.jsonl")
    callback = writer.wrap_output(lambda state: (state[0], state[-1], "u", "P"))

    assert callback(np.array([1.25, 3.5])) == (1.25, 3.5, "u", "P")
    assert writer.resumed
    np.testing.assert_allclose(
        ResultsWriter.load_state_vectors(writer.path), [[1.25, 3.5]]
    )

    resumed = ResultsWriter(writer.path)
    assert resumed.resumed
    resumed.wrap_output(lambda state: (state[0], state[-1], "u", "P"))(
        np.array([2.0, 4.0])
    )
    states = ResultsWriter.load_last_state_vectors(writer.path, n_last=1)
    np.testing.assert_allclose(states, [[2.0, 4.0]])


def test_results_writer_reports_corrupt_record(tmp_path):
    path = tmp_path / "branch.jsonl"
    path.write_text(json.dumps({"state": [1.0]}) + "\nnot-json\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"branch\.jsonl:2"):
        ResultsWriter.load_state_vectors(path)


def test_results_writer_exports_a_two_column_equilibrium_path(tmp_path):
    writer = ResultsWriter(tmp_path / "branch.jsonl")
    callback = writer.wrap_output(
        lambda state: (state[-1], state[0], "Force P [lb]", "Displacement [in]")
    )
    callback(np.array([0.25, 10.0]))
    callback(np.array([0.50, 20.0]))

    curve_path = ResultsWriter.export_equilibrium_path(writer.path)

    assert curve_path == tmp_path / "branch.txt"
    np.testing.assert_allclose(np.loadtxt(curve_path), ((10.0, 0.25), (20.0, 0.50)))
    assert "Force P [lb] | Displacement [in]" in curve_path.read_text()

"""Keep manuscript analyses, references, results, and legacy files separate."""

from pathlib import Path


EXAMPLE_DIRECTORY = (
    Path(__file__).parents[1] / "examples" / "composite_structures_submitted_paper"
)


def test_main_nonlinear_analysis_scripts_use_jax_naming():
    scripts = sorted(EXAMPLE_DIRECTORY.glob("*.py"))

    assert scripts
    for script in scripts:
        source = script.read_text(encoding="utf-8")
        assert "jax" in script.stem, script.name
        assert "jax" in source.lower(), script.name


def test_nonlinear_data_files_are_kept_out_of_analysis_directory():
    assert not list(EXAMPLE_DIRECTORY.glob("*.txt"))
    assert not list(EXAMPLE_DIRECTORY.glob("*.csv"))
    assert (EXAMPLE_DIRECTORY / "references" / "README.md").is_file()
    assert (EXAMPLE_DIRECTORY / "results" / "README.md").is_file()
    assert (EXAMPLE_DIRECTORY / "legacy" / "README.md").is_file()
    assert (EXAMPLE_DIRECTORY / "postprocessing" / "README.md").is_file()

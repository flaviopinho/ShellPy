# Tests

Use Python 3.12 with the repository dependencies installed:

```bash
python -m pip install -e .
python -m pytest -q
```

The default suite includes the existing scientific regression tests and JAX
comparisons. Symbolic geometry and JAX compilation can take several minutes.
No failing test is hidden by a skip or expected-failure marker.

For a focused check of the shared components:

```bash
python -m pytest tests/test_cache_regression.py tests/test_expansion_contract.py tests/test_constitutive_dispatch.py tests/test_inertia_analytical.py tests/test_plate_vibration.py -q
```

`legacy/_test_*.py` contains the historical scripts that were already outside
pytest discovery before the reorganization. They may use old APIs and are not
counted as passing tests. Promote each only after inspecting its assertions and
reference results. Existing test filenames are retained for compatibility.

Performance-only `test_chaching.py` moved to `benchmarks/cache_geometry.py`.
It contained timing output without correctness assertions. All four JAX timing
and memory examples moved to `benchmarks`; plotting/basis demonstrations moved
to `examples/basis_functions`; all 13 Maple worksheets moved to `docs/symbolic`.

Numerical reference provenance and outstanding paper-reproduction issues are
documented in `docs/paper-validation.md`. The captured local dependency versions
are in `docs/environment-windows-py312.txt`.

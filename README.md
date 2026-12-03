# ShellPy

ShellPy analyzes shells using Ritz approximations, differential geometry and
energy formulations. Users specify a midsurface, material, thickness,
displacement basis and loads.

## Installation

Python **3.12** is required. From a repository checkout, create and activate an
isolated environment:

```bash
python -m venv .venv
```

PowerShell: `.venv\Scripts\Activate.ps1`. Linux/macOS: `source .venv/bin/activate`.
Then install:

```bash
python -m pip install -e .
python -c "import shellpy; print(shellpy.__version__)"
```

Dependencies, including NumPy, SciPy, SymPy, JAX and pytest, are declared in
`requirements.txt`. Local verification versions are recorded in
[environment-windows-py312.txt](docs/environment-windows-py312.txt).

## Start here

```bash
python -m examples.getting_started.plate_vibration
python -m pytest -q
```

The example compares a plate bending frequency with its analytical solution,
without opening a window. Tests include scientific and JAX comparisons and can
take several minutes. See the [example guide](examples/README.md) and
[testing guide](tests/README.md).

## Código reproduzível do artigo em correção

O código, os dados de referência e os scripts que devem ser usados e alterados
para a versão em correção do artigo estão em
[examples/comstr_d_26_05228](examples/comstr_d_26_05228/). Esse é o ponto de
entrada canônico no `master`; o guia da pasta informa quais scripts reproduzem
cada caso e como executá-los.

## Structure

| Location | Responsibility |
|---|---|
| `shellpy/midsurface_geometry.py`, `mid_surface_domain.py` | Geometry and parametric domain |
| `shellpy/shell.py`, `thickness.py` | Shell model and thickness |
| `shellpy/boundary_conditions.py` | Named boundary presets |
| `shellpy/expansions/` | Ritz bases; shared evaluation in `_tensor_product.py` |
| `shellpy/materials/` | Materials and shared 3D constitutive law |
| `shellpy/numeric_integration/` | Quadrature rules and weights |
| `shellpy/_kinetic_energy.py` | Shared first-order velocity integration |
| `shellpy/koiter_tensor/`, `sanders_koiter/` | Thin-shell formulations |
| `shellpy/fsdt_tensor/`, `fsdt5/`, `fsdt6/`, `fsdt7_eas/` | First-order and EAS formulations |
| `shellpy/fsdt6_jax.py`, `shellpy/fsdt7_eas_jax/` | JAX differentiation and EAS condensation |
| `shellpy/continuationpy/`, `utils/` | Continuation and visualization |
| `examples/`, `tests/`, `benchmarks/`, `docs/symbolic/` | Demonstrations, verification, timing and Maple references |

Historical theory import paths remain available. Quadratic energy coefficients
and mass matrices remain distinct: if `T = qdot.T @ A @ qdot`, then `M = A + A.T`.
Constitutive overload registries are isolated by module.

## Scientific references

- Pinho, Prado and Silva. *Nonlinear static analysis of thin shallow and
  non-shallow shells using tensor formulation*. Engineering Structures 253
  (2022), 113674. DOI: 10.1016/j.engstruct.2021.113674.
- Pinho et al. *A unified Ritz framework for free vibration analysis of shells*.
  Composite Structures 389 (2026), 120444. DOI: 10.1016/j.compstruct.2026.120444.

[Paper-validation notes](docs/paper-validation.md) map published cases to scripts
and distinguish completed checks from outstanding reproduction work.
The [refactoring summary](docs/refactoring-summary.md) records fixed defects,
shared components, validation, and deliberately unresolved scientific questions.
The [user validation guide](docs/user-validation-guide.md) maps the main issues
to article sections, source files, and commands that can be run locally.
The [nonlinear performance report](docs/nonlinear-performance-report.md) measures
JAX, quadrature, continuation and plotting costs and prioritizes optimizations.

## Contributing

Include numerical regression tests when changing a formulation. Document units,
reference provenance and tolerances; assess convergence before changing expected
results. Performance scripts belong in `benchmarks/`.

Licensed under the MIT License; see [LICENSE](LICENSE).

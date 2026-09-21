# Refactoring summary

This document describes the current local refactoring relative to commit
`f4f52f6418cd307d12a5fd9b3ca2c765bc8903fa`.

## Correctness fixes

- Cache keys now distinguish function identity, scalar type, array shape, dtype,
  and content. Mutable model objects bypass the global cache when no safe content
  key exists. Cache clearing tolerates material classes without an instance cache.
- `multipledispatch` registries are local to each module. Importing FSDT5,
  FSDT6, and FSDT7 together no longer causes identically named constitutive
  functions to overwrite one another.
- `OrthotropicMaterial` now stores and uses the supplied `G_12`, `G_13`, and
  `G_23` values. Previously they were discarded and recomputed from Young's
  moduli and Poisson ratios.
- Laminate indexing now accepts a scalar thickness coordinate on scalar or grid
  surface coordinates. Layups explicitly require normalized ply thicknesses to
  cover `[-1, 1]`, and average density no longer references a missing attribute.
- The JAX strain test was updated to pass precomputed geometry arrays, matching
  the current kernel contract. The test now also checks the condensed tangent
  against a directional finite difference.
- The package no longer declares itself as an installation dependency.
- Nonlinear examples retain their existing three-dimensional subplot instead
  of replacing it with a two-dimensional `Axes` before calling `plot_surface`.

## Removed duplication

- `TensorProductExpansion` owns DOF mapping, basis evaluation, first and second
  derivatives, and superposition for eigenfunction, enriched-cosine, Legendre,
  and Chebyshev bases.
- FSDT5, FSDT6, and FSDT7/EAS share first-order inertia assembly while retaining
  the five-field/two-director and six-field/three-director distinction.
- FSDT6 and FSDT7/EAS share the full 3D constitutive implementation.
- Three-dimensional engineering-strain Voigt conversion and orthotropic
  compliance inversion have single implementations.
- The AST duplicate scanner reports zero identical function-body groups in the
  library after standalone continuation and rendering scripts were moved to
  `examples/`.

## Tests added or strengthened

- Cache collisions and clearing behavior.
- Common expansion mapping, superposition, derivatives, malformed definitions,
  and custom mappings across four basis families.
- Constitutive dispatch isolation and the homogeneous limit of graded material.
- Exact inertia moments for uniform and linearly graded density in nonorthogonal
  coordinates.
- Laminate thickness convention, scalar/grid indexing, and average density.
- Supplied orthotropic shear moduli.
- Shared 3D Voigt conversion.
- End-to-end plate vibration against an analytical frequency.
- JAX/NumPy strain, internal-force and tangent comparisons, including tangent
  symmetry, zero-state force, and a directional derivative.

## Repository organization

- Performance and memory scripts: `benchmarks/`.
- Small basis demonstrations: `examples/basis_functions/`.
- Continuation and rendering demonstrations formerly inside the package:
  `examples/continuation/` and `examples/visualization/`.
- Maple reference worksheets: `docs/symbolic/`.
- Historical non-collected test scripts: `tests/legacy/`.
- Introductory analytical example: `examples/getting_started/plate_vibration.py`.

README files now explain the purpose and execution contract of these locations.
Article cases and unresolved scientific provenance are recorded in
`paper-validation.md`.

## Verification

- Complete automated suite: 70 tests passed.
- Package byte-compilation completed without errors.
- The editable environment has no broken declared dependencies (`pip check`).
- The duplicate-function scanner reports zero candidates in `shellpy/`.
- A reduced two-mode run of the laminated cylindrical-panel example completes;
  it is a smoke test and is not a converged reproduction of the paper table.

## Deliberately unresolved

- The published nonlinear equilibrium paths have not yet been reproduced from
  the Python implementation. The first article reports a Matlab integration and
  continuation workflow, so numerical equivalence requires explicit study.
- Several older assemblers still print progress directly. Converting all of
  them to a consistent logging/progress interface is a separate API change.
- Legacy scripts are preserved but not counted as passing tests. Each needs a
  source value, units, tolerance, and current API migration before promotion.

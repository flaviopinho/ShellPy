# Examples

Install ShellPy in a Python 3.12 environment (`python -m pip install -e .`).
Run the following commands from the repository root. Examples are source files,
not part of the installed library distribution.

## Start here

```bash
python -m examples.getting_started.plate_vibration
```

This small, noninteractive example compares a plate bending frequency with its
analytical value. It is also exercised by `tests/test_plate_vibration.py`.

## Organization

| Directory | Purpose |
|---|---|
| `getting_started` | Small examples with explicit expected results |
| `basis_functions` | Basis plots and symbolic/eigenfunction demonstrations, moved from `tests` |
| `continuation` | Standalone predator-prey demonstrations of continuation algorithms |
| `visualization` | Standalone scripts used to render shell geometries |
| `linear_normal_modes` | General free-vibration studies |
| `linear_static_analysis` | Linear static response |
| `comstr_d_26_05228` | Reproducibility package for manuscript COMSTR-D-26-05228 |
| `linear_buckling` | Buckling experiments |
| `EngineeringStructures113674` | Candidates for reproducing the first published article |
| `CompositeStructures120444` | Candidates for reproducing the second published article |
| `fidelity_model` | Fidelity and Abaqus experiments requiring additional tools |

The `fem_models` subdirectories contain external solver inputs and scripts;
they are not ordinary Python examples. Historical plots and comparison data
remain next to their source examples.

## Laminated cylindrical panel

Run a short smoke calculation without plotting:

```bash
python -m examples.CompositeStructures120444.cantilevered_cylindrical_panel_laminated_eas --modes 2 --integration 4 4 8
```

The full existing discretization uses `--modes 15 --integration 20 20 8`.
Add `--plot` to generate mode images through PyVista. The reusable
`run_analysis(n_modes=15, integration=(20, 20, 8), plot=False)` function returns
frequencies, mode vectors and shell objects for all three layups.

Reference values and validation notes for Table 6 are recorded in
[paper validation](../docs/paper-validation.md).

## Large-deformation manuscript benchmarks

The maintained nonlinear analyses use JAX automatic differentiation and the
filename convention `<benchmark>_<theory>_jax.py`. Reference curves, calculated
results, postprocessing scripts, and older NumPy implementations are stored in
separate subdirectories.

See the [COMSTR-D-26-05228 reproducibility guide](comstr_d_26_05228/README.md)
for the complete Section 3.1–3.5 mapping, run commands, theory names, and
benchmark references. Scientific validation checkpoints remain in
[paper validation](../docs/paper-validation.md).

> Para modificar o código da versão em correção do artigo, usar diretamente a
> pasta [comstr_d_26_05228](comstr_d_26_05228/). Ela é a árvore canônica do
> artigo no `master`.

## Reusable nonlinear plots

Nonlinear examples use `NonlinearAnalysisPlotter` instead of defining their own
Matplotlib callbacks. A reference curve is optional and may be loaded directly
from a text file with column and unit conversions:

```python
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve

reference = ReferenceCurve.from_file(
    "reference.txt", delimiter=";", x_scale=1.0, y_scale=1.0,
    label="Abaqus",
)
plotter = NonlinearAnalysisPlotter(
    "displacement / thickness", "load",
    reference=reference,
    shell=shell,
    displacement_scale=shell.thickness(),
    update_interval=1,
)

continuation_model["plotter"] = plotter
plotter.show()
```

The plotter keeps the reference curve, computed branch, and deformation in one
window. Set `update_interval=5` or `10` for large models to reduce display cost
without changing the numerical solution. The migrated command-line examples
also accept `--plot-update-interval 5`. The three examples under
`EngineeringStructures113674` and the four large-deformation benchmarks use
this interface.

## Continuation performance options

`Continuation2` accepts a small immutable `ContinuationOptions` object. The
article examples enable the two low-risk optimizations explicitly:

```python
from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.utils import shell_stability_symmetric

model = {
    "residue": residual,
    "jacobian": jacobian,
    "evaluate": residual_and_jacobian,
    "stability_check": shell_stability_symmetric,
    # Remaining model entries...
}
options = ContinuationOptions(
    combined_evaluation=True,       # One JAX call for force and tangent.
    tangent_method="bordered",      # QR remains the automatic fallback.
    jacobian_update_interval=1,     # Full Newton: update every iteration.
    stability_check_interval=1,     # Check every accepted point.
)
continuation = Continuation2(model, options)
```

Use `tangent_method="qr"` or `combined_evaluation=False` to reproduce the old
execution path. The maintained article scripts keep these continuation choices
as named constants near the top of each file. `JACOBIAN_UPDATE_INTERVAL` and
`STABILITY_CHECK_INTERVAL` are also explicit and remain at one in the saved
configurations.

The symmetric stability callback verifies tangent symmetry before using
`eigvalsh`. It raises a clear error for a nonconservative or insufficiently
symmetric tangent instead of silently changing the stability calculation.

For example, the default low-risk configuration is run directly after checking
the constants in the script:

```bash
python -m examples.comstr_d_26_05228.asymmetric_cross_ply_plate_strip_fsdt7_eas_jax
```

The legacy tangent calculation can be selected by changing `TANGENT_METHOD` to
`"qr"` in that script for a direct comparison:

```bash
python -m examples.comstr_d_26_05228.asymmetric_cross_ply_plate_strip_fsdt7_eas_jax
```

## Matrix-free Newton-Krylov continuation

`Continuation3` is an experimental high-performance path follower for models
that can provide Jacobian-vector products. Its smallest complete example traces
a cubic curve with two turning points:

```bash
python -m examples.continuation.newton_krylov_cubic --plot
```

The implementation uses GMRES or LGMRES without assembling the augmented
Jacobian. FSDT6 and FSDT7-EAS JAX factories expose compatible products through
`include_jvp=True`. See [Continuation3 documentation](../docs/continuation3.md)
for the shell adapter, preconditioning, fallback and validation guidance.

Some historical examples are interactive or expensive. They are retained as
research material, not all certified as working demonstrations. Timing scripts
are in `../benchmarks`; Maple worksheets are in `../docs/symbolic`.

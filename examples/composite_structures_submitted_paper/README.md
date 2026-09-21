# Composite structures from the submitted paper

This directory contains the numerical examples for the working manuscript
*Geometrically Nonlinear Analysis of Laminated Composite Shells Under Large Deformations Using a Seven-Parameter EAS–Ritz Formulation*.

The main analysis filenames follow one convention:

```text
<benchmark>_<theory>_jax.py
```

`fsdt6` denotes the six-parameter first-order shear-deformation theory and
`fsdt7_eas` denotes the seven-parameter theory with enhanced assumed strain.
All main analyses use JAX automatic differentiation for internal forces and
tangent matrices.

## Manuscript cases

| Section | Benchmark | JAX scripts | Benchmark source |
|---|---|---|---|
| 3.1 | Asymmetric cross-ply plate strip | `asymmetric_cross_ply_plate_strip_fsdt6_jax.py`; `asymmetric_cross_ply_plate_strip_fsdt7_eas_jax.py` | Kreja and Schmidt (2006), DOI 10.1016/j.ijnonlinmec.2005.06.009 |
| 3.2 | Clamped-hinged circular arch | `clamped_hinged_circular_arch_fsdt6_jax.py` | DaDeppo and Schmidt (1975), DOI 10.1115/1.3423736 |
| 3.3 | Clamped laminated cylindrical panel | `clamped_laminated_cylindrical_panel_fsdt7_eas_jax_sym.py` | Tsai, Palazotto, and Dennis (1991), DOI 10.1016/0168-874X(91)90016-S |
| 3.4 | Pinched laminated hemisphere with an 18-degree hole | `pinched_laminated_hemisphere_with_hole_fsdt6_jax.py`; `pinched_laminated_hemisphere_with_hole_fsdt7_eas_jax.py` | Sze, Liu, and Lo (2004), DOI 10.1016/j.finel.2003.11.001; laminated variant in Kreja and Schmidt (2006) |
| 3.5 | Clamped semicylindrical shell | `clamped_semicylindrical_shell_fsdt6_jax.py`; `clamped_semicylindrical_shell_fsdt7_eas_jax.py` | Sze, Liu, and Lo (2004), DOI 10.1016/j.finel.2003.11.001 |

`asymmetric_cross_ply_plate_strip_fsdt6_continuation3_jax.py` reuses the
Section 3.1 FSDT6 model with the experimental matrix-free Newton-Krylov
continuation method.

## Directory structure

- `references/` contains external or digitized comparison curves. Its README
  records what is known about every curve's provenance.
- `results/` contains paths calculated by ShellPy. These files are outputs,
  not external references.
- `postprocessing/` contains scripts that compare saved ShellPy results with
  reference curves.
- `fem/abaqus/` contains reproducible generators for complete Abaqus S4R and
  C3D20 models. They cover the clamped laminated cylindrical panel, the
  pinched laminated hemisphere with a hole and the clamped semicylindrical
  shell subjected to an end point load.
- `legacy/` contains the older NumPy/tensor and Koiter scripts. They remain
  available for historical comparison but are not the main manuscript inputs.

The existing cylindrical-panel file labeled `abaqus_c3d20` remains an external
reference curve. The new C3D20 generator is reproducible, but it does not claim
to be the undocumented source of that previously supplied curve.

## Running an analysis

Run an analysis from the repository root with the project interpreter. Each
analysis script has a direct configuration block near the top. This keeps the
mode count, integration rule, continuation limits, and plotting choices visible
in the source instead of hiding a published setup behind command-line defaults.

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\clamped_semicylindrical_shell_fsdt6_jax.py
```

To make a short development run, edit `MODES`, `INTEGRATION`, and `MAX_STEPS`
in the selected script. The same pattern is used by every main JAX analysis.
The Abaqus generators and postprocessors remain command-line utilities because
they produce files or figures rather than a published nonlinear path.

The default constants reproduce the discretizations used for the saved
results. Set `NO_ANIMATION = True` to disable the live plot; use
`PLOT_UPDATE_INTERVAL` only to control screen redraws.
All main examples draw the deformation at its physical `1:1` scale by
default. The equilibrium diagram may still use a normalized displacement such
as `u_3/h`; that normalization is not applied to the three-dimensional
geometry. Set `DEFORMATION_SCALE` to a value other than one only when a
deliberately amplified deformation is useful for visualization.

The two pinched-hemisphere examples automatically overlay three validation
curves: the published LRT56 reference and the newly exported Abaqus S4R and
C3D20 results. Their default continuation limit is `P = 1000 lb`, covering
the complete Abaqus paths; change `MAXIMUM_LOAD` in the script if a new study
needs another limit. To inspect those
references without running ShellPy, use:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\postprocessing\plot_pinched_laminated_hemisphere_with_hole.py
```

The hemisphere examples expose the pseudo-arclength controls as constants.
`INITIAL_STEP` sets the first step and `MAXIMUM_STEP` limits the adaptive step;
increasing them reduces the number of calculated points when the Newton
corrector converges reliably. `TARGET_NEWTON_ITERATIONS` controls how quickly
the step grows. `RESIDUAL_TOLERANCE` and `INCREMENT_TOLERANCE` are the Newton
stopping criteria and retain the values used for the saved paths.

The current integration API interprets `integration=N` as `N` subintervals
with a four-point Gauss rule in every subinterval. This distinction must be
considered when reproducing a manuscript statement such as “12 x 12 x 12
Gauss integration”.

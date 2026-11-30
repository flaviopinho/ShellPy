# COMSTR-D-26-05228 reproducibility package

## Geometrically Nonlinear Analysis of Laminated Composite Shells Under Large Deformations Using a Seven-Parameter EAS–Ritz Formulation

Caleb Gomes Pitaluga, Flávio Augusto Xavier Carneiro Pinho, Ramon Silva, and Frederico Martins Alves da Silva.

This file lists the commands, input variables, and result files used to reproduce the equilibrium paths presented in the article. Run the commands from the ShellPy repository root in PowerShell.

```powershell
$py = ".\.venv\Scripts\python.exe"
$case = ".\examples\comstr_d_26_05228"
$abaqusDir = "$case\fem\abaqus"
$generated = "$abaqusDir\generated"
$abaqus = "C:\SIMULIA\Commands\abaqus.bat"  # adjust if necessary
```

ShellPy equilibrium paths are included under `results/`, so the postprocessing commands can be run without repeating the analyses. The analysis commands below allow these results to be recomputed. Abaqus and literature reference curves are stored under `references/`. Checkpoints, temporary files, and generated plots are excluded from version control.

## Article figures

| Figure | Analysis file(s) | Main variables | Result file(s) | Plot file |
|---|---|---|---|---|
| Fig. 2, asymmetric cross-ply plate strip | `asymmetric_cross_ply_plate_strip_fsdt6_jax.py`; `asymmetric_cross_ply_plate_strip_fsdt7_eas_jax.py` | `MODES=8`; `INTEGRATION=8` | `asymmetric_cross_ply_plate_strip_fsdt6_jax__m8_q8.txt`; `asymmetric_cross_ply_plate_strip_fsdt7_eas_jax__m8_q8.txt` | `postprocessing/plot_asymmetric_cross_ply_plate_strip.py` |
| Fig. 4, clamped-hinged circular arch | `clamped_hinged_circular_arch_fsdt6_jax.py`; retained seven-parameter result | `MODES=20`; `INTEGRATION_X=50`; `INTEGRATION_Y=1`; `INTEGRATION_Z=4` | `clamped_hinged_circular_arch_fsdt6_jax__m20_q50x1x4.txt`; `clamped_hinged_circular_arch_fsdt7_eas_jax__m20_q50x1x4.txt` | `postprocessing/plot_clamped_hinged_circular_arch.py` |
| Fig. 6, laminated cylindrical panel | `clamped_laminated_cylindrical_panel_fsdt6_jax_sym.py`; `clamped_laminated_cylindrical_panel_fsdt7_eas_jax_sym.py` | `MODES=12`; `INTEGRATION=12`; `INTEGRATION_Z=8` | `clamped_laminated_cylindrical_panel_fsdt6_jax__m12_q12_z8.txt`; `clamped_laminated_cylindrical_panel_fsdt7_eas_jax__m12_q12_z8.txt` | `postprocessing/plot_clamped_laminated_cylindrical_panel.py` |
| Fig. 8, pinched laminated hemisphere | `pinched_laminated_hemisphere_with_hole_fsdt6_jax.py`; `pinched_laminated_hemisphere_with_hole_fsdt7_eas_jax.py` | `MODES=12`; `INTEGRATION=12`; `MAXIMUM_LOAD=1000` | `pinched_laminated_hemisphere_with_hole_fsdt6_jax__m12_q12.txt`; `pinched_laminated_hemisphere_with_hole_fsdt7_eas_jax__m12_q12.txt` | `postprocessing/plot_pinched_laminated_hemisphere_with_hole.py` |
| Fig. 10, clamped semicylindrical shell | `clamped_semicylindrical_shell_fsdt6_jax.py`; `clamped_semicylindrical_shell_fsdt7_eas_jax.py` | `MODES=14`; `INTEGRATION=14`; `BASIS="enriched"`; `h=0.03`; `nu=0.30` | `clamped_semicylindrical_shell_fsdt6_jax__14modos_14_14_14.txt`; `clamped_semicylindrical_shell_fsdt7_eas_jax__14modos_14eas_14_14_14.txt` | `postprocessing/plot_clamped_semicylindrical_shell.py` |
| Fig. 12(a), thickness sensitivity | semicylinder analysis files | `MODES=12`; `INTEGRATION=14`; `h=0.06`; `nu=0.30` | files under `results/reviewer_studies/semicylinder_thickness_h0p06/` | — |
| Fig. 12(b), Poisson-ratio sensitivity | semicylinder analysis files | `MODES=12`; `INTEGRATION=14`; `h=0.03`; `nu=0.45` | files under `results/reviewer_studies/semicylinder_poisson_0p45/` | — |

Run an analysis or a plot with:

```powershell
& $py "$case\<analysis_file.py>"
& $py "$case\postprocessing\<plot_file.py>" --no-show
```

Set `NO_ANIMATION=True` in an analysis file for a batch run. `INTEGRATION=n` denotes `n` integration subintervals, each evaluated with four Gauss points.

## Appendix convergence studies

| Study | Data used | Plot file |
|---|---|---|
| Displacement approximation | 6, 8, 10, and 14 displacement modes | `postprocessing/plot_semicylindrical_shell_displacement_convergence.py` |
| EAS approximation | 2, 4, 6, 8, 10, and 14 EAS modes | `postprocessing/plot_semicylindrical_shell_eas_convergence.py` |
| Numerical integration | 4, 6, 8, 10, 12, and 14 integration subintervals | `postprocessing/plot_semicylindrical_shell_integration_convergence.py` |
| Abaqus mesh | `6x6x2`, `10x10x2`, `20x20x2`, `30x30x2`, and `40x40x2` C3D20 meshes | `postprocessing/plot_semicylindrical_shell_fem_mesh_convergence.py` |

The ShellPy convergence files are stored under `results/reviewer_studies/`. The Abaqus mesh-convergence curves are stored under `references/abaqus/reviewer_studies/semicylinder_mesh_convergence/`.

## Abaqus input files

### Laminated cylindrical panel

The verified displacement-control input used for Fig. 6 is:

```text
fem/abaqus/generated/clamped_laminated_cylindrical_panel_c3d20_40x40x8_dispctrl.inp
```

Run the model and extract its curve with:

```powershell
Push-Location $generated
& $abaqus job=panel_c3d20_40x40x8_dispctrl_run input=clamped_laminated_cylindrical_panel_c3d20_40x40x8_dispctrl.inp cpus=8 interactive
& $abaqus python ..\extract_clamped_laminated_cylindrical_panel_dispctrl_curve.py
Pop-Location
```

To generate a new panel input, set `--elements-axial`, `--elements-circumferential`, `--element-type`, and `--output`. The eight laminate plies give eight elements through the thickness.

```powershell
& $py "$abaqusDir\generate_clamped_laminated_cylindrical_panel_c3d20.py" --elements-axial 40 --elements-circumferential 40 --element-type C3D20 --output "$generated\clamped_laminated_cylindrical_panel_c3d20_40x40x8.inp"
```

### Pinched laminated hemisphere

Set `--elements-polar`, `--elements-azimuthal`, `--elements-through-thickness`, `--element-type`, and `--output`.

```powershell
& $py "$abaqusDir\generate_pinched_laminated_hemisphere_with_hole_c3d20.py" --elements-polar 32 --elements-azimuthal 128 --elements-through-thickness 3 --element-type C3D20 --output "$generated\pinched_laminated_hemisphere_with_hole_c3d20.inp"
```

### Clamped semicylindrical shell

Set `--elements-axial`, `--elements-circumferential`, `--elements-through-thickness`, `--element-type`, and `--output`. The following command generates the inputs used in the mesh-convergence study:

```powershell
foreach ($n in 6,10,20,30,40) {
    & $py "$abaqusDir\generate_clamped_semicylindrical_shell_c3d20.py" --elements-axial $n --elements-circumferential $n --elements-through-thickness 2 --element-type C3D20 --output "$generated\clamped_semicylindrical_shell_c3d20_${n}x${n}x2.inp"
}
```

For the sensitivity studies, use the same generator and change `THICKNESS` to `0.06` for Fig. 12(a), or `POISSON_RATIO` to `0.45` for Fig. 12(b).

Run any generated Abaqus model with:

```powershell
Push-Location $generated
& $abaqus job=<job_name> input=<input_file.inp> cpus=8 interactive
Pop-Location
```

The original Abaqus input files for the plate strip and circular arch are not stored in this directory; their extracted reference curves are under `references/abaqus/`.

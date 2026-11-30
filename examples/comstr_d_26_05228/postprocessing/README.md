# Postprocessing

These scripts read calculated paths from `../results/` and comparison curves
from `../references/`. They do not run a shell analysis. Every script writes a
publication-ready figure to `generated/` and opens it unless `--no-show` is
used.

- `plot_asymmetric_cross_ply_plate_strip.py`
- `plot_clamped_hinged_circular_arch.py`
- `plot_clamped_laminated_cylindrical_panel.py`
- `plot_clamped_semicylindrical_shell.py`
- `plot_pinched_laminated_hemisphere_with_hole.py`
- `plot_semicylindrical_shell_displacement_convergence.py`
- `plot_semicylindrical_shell_eas_convergence.py`
- `plot_semicylindrical_shell_integration_convergence.py`
- `plot_semicylindrical_shell_fem_mesh_convergence.py`

`comparison_plotting.py` provides common result loading, figure output, and
missing-result reporting. `pinched_hemisphere_reference_curves.py` and
`semicylindrical_shell_reference_curves.py` are shared by their respective
analyses and postprocessors.

Run every postprocessor from the repository root with:

```powershell
$env:MPLBACKEND = "Agg"
Get-ChildItem examples\comstr_d_26_05228\postprocessing\plot_*.py |
    ForEach-Object { & ".venv\Scripts\python.exe" $_.FullName --no-show }
```

## Current result coverage

| Manuscript case | References ready | ShellPy path ready |
|---|---|---|
| Asymmetric cross-ply plate strip | Kreja and Schmidt (2006); Abaqus C3D20 | FSDT6 and FSDT7-EAS paths are available (`m8`, `q8`). |
| Clamped-hinged circular arch | Kreja and Schmidt (2006); Abaqus C3D20 | FSDT6 and FSDT7-EAS paths are available (`m20`, `q50x1x4`). |
| Clamped laminated cylindrical panel | Kreja and Schmidt (2006), LRT56; Abaqus C3D20 | FSDT6 (`m12`, `q8`, `z8`) and FSDT7-EAS (`m12`, `q12`, `z8`) paths are available. |
| Pinched laminated hemisphere with a hole | Kreja and Schmidt (2006), LRT56; Abaqus C3D20 | Complete FSDT6 and FSDT7-EAS paths are available. |
| Clamped semicylindrical shell | Sze, Liu, and Lo (2004); Abaqus C3D20 | FSDT6 and FSDT7-EAS paths are available (`m14`, `q14`). |
| Appendix convergence studies | Abaqus C3D20 mesh sequence | Displacement, EAS, integration, and finite-element refinement data supplied for the revision are available. |

All comparison paths required by these postprocessors are available. The
published semicylinder curve is identified by its literature source, Sze,
Liu, and Lo (2004).

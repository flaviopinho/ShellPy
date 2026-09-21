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

`comparison_plotting.py` provides common result loading, figure output, and
missing-result reporting. `pinched_hemisphere_reference_curves.py` and
`semicylindrical_shell_reference_curves.py` are shared by their respective
analyses and postprocessors.

Run every postprocessor from the repository root with:

```powershell
$env:MPLBACKEND = "Agg"
Get-ChildItem examples\composite_structures_submitted_paper\postprocessing\plot_*.py |
    ForEach-Object { & ".venv\Scripts\python.exe" $_.FullName --no-show }
```

## Current result coverage

| Manuscript case | References ready | ShellPy path ready |
|---|---|---|
| Asymmetric cross-ply plate strip | Kreja and Schmidt (2006) | FSDT6 and FSDT7-EAS paths are available (`m8`, `q8`). |
| Clamped-hinged circular arch | Kreja and Schmidt (2006); analytical origin DaDeppo and Schmidt (1975) | FSDT6 path is available (`m20`, `q50x1x4`). |
| Clamped laminated cylindrical panel | Kreja and Schmidt (2006) LRT56; Abaqus S4R; Abaqus C3D20 | FSDT7-EAS path is available (`m8`, `q10`). |
| Pinched laminated hemisphere with a hole | Kreja and Schmidt (2006) LRT56; Abaqus S4R; Abaqus C3D20 | Complete FSDT6 and FSDT7-EAS paths are available. |
| Clamped semicylindrical shell | Sze, Liu, and Lo (2004), Abaqus S4R; present Abaqus C3D20 | FSDT6 and FSDT7-EAS paths are available (`m14`, `q14`). |

All planned Abaqus comparison paths are now available. The published
semicylinder curve is identified as an Abaqus S4R result from Sze, Liu, and Lo
(2004).

# Reference curves

Reference curves are named as:

```text
<benchmark>_<source-or-type>.txt
```

Published curves include the authors and year in their filenames. Curves
calculated for the present work identify the solver and element formulation
and are stored in `abaqus/`.

| File | Meaning and provenance |
|---|---|
| `asymmetric_cross_ply_plate_strip_kreja_schmidt_2006.txt` | Digitized comparison curve attributed to Kreja and Schmidt (2006), DOI 10.1016/j.ijnonlinmec.2005.06.009. It was originally supplied as `asymmetric_cross_ply_plate_strip_ref.txt`. |
| `clamped_hinged_circular_arch_kreja_schmidt_2006.csv` | Digitized curve from the arch example reproduced by Kreja and Schmidt (2006). The underlying analytical benchmark is due to DaDeppo and Schmidt (1975), DOI 10.1115/1.3423736. |
| `clamped_laminated_cylindrical_panel_lrt56_kreja_schmidt_2006.txt` | LRT56 curve attributed by the supplied input to Kreja and Schmidt (2006), DOI 10.1016/j.ijnonlinmec.2005.06.009. |
| `pinched_laminated_hemisphere_lrt56_kreja_schmidt_2006.txt` | LRT56 curve attributed by the supplied input to Kreja and Schmidt (2006). Its force coordinate is multiplied by 2 when plotted with the quarter-shell and complete Abaqus results. The stored data remain unchanged. |
| `abaqus/clamped_laminated_cylindrical_panel_abaqus_s4r.txt` | Abaqus S4R equilibrium path exported from the complete panel model for the present work. The supplied decimal-comma file was converted to portable decimal-point notation without changing its values. |
| `abaqus/clamped_laminated_cylindrical_panel_abaqus_c3d20.txt` | Abaqus C3D20 comparison curve for manuscript Section 3.3. |
| `abaqus/clamped_semicylindrical_shell_abaqus_c3d20.txt` | Abaqus C3D20 equilibrium path exported from the complete solid semicylindrical-shell model. |
| `abaqus/pinched_laminated_hemisphere_with_hole_abaqus_s4r.txt` | Abaqus S4R equilibrium path exported from the complete hemisphere model. |
| `abaqus/pinched_laminated_hemisphere_with_hole_abaqus_c3d20.txt` | Abaqus C3D20 equilibrium path exported from the complete solid model. |
| `clamped_semicylindrical_shell_sze_liu_lo_2004_abaqus_s4r.txt` | Published Abaqus S4R reference curve from the Sze, Liu, and Lo (2004) benchmark. |

These files must remain read-only inputs during an analysis. ShellPy-generated
paths belong in `../results/`.

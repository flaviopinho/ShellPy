# Abaqus reference curves

These files contain equilibrium paths exported from the complete Abaqus
models generated in `../../fem/abaqus/`.

| File | Original file | Element formulation | Data points |
|---|---|---|---:|
| `clamped_laminated_cylindrical_panel_abaqus_s4r.txt` | `casca cilindrica abatida s4r.txt` | S4R | 1399 |
| `clamped_laminated_cylindrical_panel_abaqus_c3d20.txt` | earlier supplied curve | C3D20 | 32 |
| `clamped_semicylindrical_shell_abaqus_c3d20.txt` | `semi cilindro C3D20 (1).txt` | C3D20 | 1715 |
| `pinched_laminated_hemisphere_with_hole_abaqus_c3d20.txt` | `hemiesfera C3D20 (1).txt` | C3D20 | 93 |
| `pinched_laminated_hemisphere_with_hole_abaqus_s4r.txt` | `hemiesfera S4R (1).txt` | S4R | 105 |

The source exports used decimal commas. Repository copies use decimal points.
Panel and semicylinder files store displacement followed by load. Hemisphere
files store force followed by inward radial displacement:

```text
panel:     displacement_uz_in load_P_lb
semicylinder: displacement_uz_m load_P_kN
hemisphere: force_P_lb inward_radial_displacement_in
```

No interpolation, smoothing, or scaling was applied. The C3D20 and S4R source
files have different SHA-256 checksums and contain different equilibrium
paths. These are reference inputs and must not be overwritten by a ShellPy
analysis.

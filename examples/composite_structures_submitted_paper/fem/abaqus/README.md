# Abaqus finite-element models

These scripts generate complete Abaqus/Standard S4R and C3D20 models for the
nonlinear ShellPy benchmarks. Every model uses the complete geometry; no
symmetry planes or fractional load corrections are used in Abaqus.

The shared `abaqus_inp.py` module writes the S4R meshes. The companion
`abaqus_solid_inp.py` module offsets the same parametric middle surface along
its normal and creates twenty-node bricks. Both writers define curvilinear
material orientations, loads, boundary conditions, output requests and a
geometrically nonlinear static Riks step. Abaqus/CAE is not required to
generate the input files.

## Clamped laminated cylindrical panel

The complete panel covers `x = -5.5 ... 5.5 in` and
`theta = -0.5 ... 0.5 rad`. Both curved edges are clamped, and the central
load acts in the inward surface-normal direction. The shell model has a
default `50 x 50` S4R mesh:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_clamped_laminated_cylindrical_panel_s4r.py
```

The solid counterpart uses a moderate `20 x 20` in-plane mesh and one C3D20
element for each of the eight physical plies. Therefore, its preliminary mesh
has 3,200 elements, with eight elements through the thickness:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_clamped_laminated_cylindrical_panel_c3d20.py
```

The former `50 x 50 x 8` mesh remains available for a convergence check with
`--elements-axial 50 --elements-circumferential 50`.

## Clamped semicylindrical shell with an end point load

This model is the complete version of the Sze, Liu, and Lo benchmark used by
the ShellPy Section 3.5 examples. Its middle-surface dimensions and material
are `R = 1.016 m`, `L = 3.048 m`, `h = 0.03 m`, `E = 20.685 MPa` and
`nu = 0.3`. The complete circumferential range is
`theta = -pi/2 ... pi/2`; no symmetry boundary is used.

The `x = 0` curved edge is clamped. On both straight longitudinal edges, the
S4R model restrains vertical displacement and rotation about the global
y-axis. A downward reference load of `1000 N` acts at the crown of the free
edge. Thus, for this input file, the Riks load proportionality factor has the
same numerical value as the applied load in kN. The default S4R mesh is
`40 x 40`, matching the discretization reported for the reference solution:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_clamped_semicylindrical_shell_s4r.py
```

The solid model uses a preliminary `16 x 16` in-plane mesh and two C3D20
elements through the single material layer:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_clamped_semicylindrical_shell_c3d20.py
```

C3D20 elements have only translational nodal degrees of freedom. Consequently,
the solid model applies zero vertical displacement through both longitudinal
side faces but cannot impose the independent shell rotation about the global
y-axis. This distinction must be stated when comparing its result with S4R or
ShellPy. The monitored response is the global vertical displacement at the
loaded crown point; plot `-U3` against the load `P [kN] = LPF`.

## Pinched laminated hemisphere with a hole

The complete hemisphere covers all 360 degrees and has a periodic azimuthal
mesh, so there is no seam. Four point loads act at the equator. Three minimal
global supports remove the six rigid-body motions without introducing symmetry
planes. The refined shell model has a default `96 x 384` S4R mesh, totaling
36,864 elements:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_pinched_laminated_hemisphere_with_hole_s4r.py
```

The hemisphere has one physical lamina. Its refined solid model uses a
`32 x 128` in-plane mesh and three C3D20 elements through the thickness by
default, totaling 12,288 elements. Two elements through the thickness remain
the minimum accepted by the generator:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_pinched_laminated_hemisphere_with_hole_c3d20.py
```

The previous intermediate meshes remain available without modifying the
scripts:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_pinched_laminated_hemisphere_with_hole_s4r.py --elements-polar 64 --elements-azimuthal 256 --output hemisphere_s4r_intermediate.inp
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_pinched_laminated_hemisphere_with_hole_c3d20.py --elements-polar 24 --elements-azimuthal 96 --elements-through-thickness 3 --output hemisphere_c3d20_intermediate.inp
```

## Solid-model conventions

For both solid models, each shell point-force resultant is divided equally
between nodes on the inner and outer surfaces. The forces are collinear with
the shell normal, so they reproduce the specified resultant without an
artificial moment about the middle surface. The history displacement is taken
at the corresponding middle-surface node.

`C3D20` with full integration is the default. The same scripts can generate
`C3D20R` for an explicitly documented element-formulation comparison:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_clamped_laminated_cylindrical_panel_c3d20.py --element-type C3D20R --output panel_c3d20r.inp
```

Do not mix C3D20 and C3D20R results in a convergence table without identifying
the formulation. Refine the in-plane mesh and the number of elements through a
single lamina independently.

## Running Abaqus

The generated files are placed in `generated/`. Before solving, ask Abaqus to
parse and check the model without running the nonlinear analysis:

```text
abaqus job=<job-name> input=<file-name>.inp datacheck interactive
```

After a successful data check, submit the analysis with:

```text
abaqus job=<job-name> input=<file-name>.inp interactive
```

History output at every monitored middle-surface node is stored in global
Cartesian components. This avoids the Abaqus/CAE input-reader warning for the
unsupported `*NODE OUTPUT, GLOBAL=NO` parameter. Use the following components
for the equilibrium curves:

- cylindrical panel, central node: downward displacement is `-U3`;
- clamped semicylinder, loaded crown node: downward displacement is `-U3` and
  `P [kN] = LPF`;
- hemisphere, positive-x node: inward radial displacement is `-U1`;
- hemisphere, positive-y node: outward radial displacement is `U2`;
- hemisphere, negative-x node: inward radial displacement is `U1`;
- hemisphere, negative-y node: outward radial displacement is `-U2`.

Full field output is written every ten increments to limit the ODB size.

Use the command-line mesh options to perform convergence studies. For example:

```powershell
& ".venv\Scripts\python.exe" examples\composite_structures_submitted_paper\fem\abaqus\generate_clamped_laminated_cylindrical_panel_c3d20.py --elements-axial 80 --elements-circumferential 80
```

The input generators are deterministic and can also be run by a standard
Python 3 interpreter. Abaqus is only needed to solve the generated model.

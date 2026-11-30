# ShellPy results

This directory contains equilibrium paths calculated by the examples in the
parent directory. Filenames use the same benchmark and theory names as their
generating scripts. External Abaqus, ANSYS, and published curves belong in
`../references/`.

Output filenames use the analysis name followed by a double underscore and
the numerical discretization, for example
`clamped_semicylindrical_shell_fsdt6_jax__m14_q14.txt`. The `m` tag is the
number of trial functions (modes) per coordinate. The `q` tag is the number of
integration subintervals in each parametric direction; ShellPy evaluates four
Gauss points in every subinterval. A rectangular rule may include its three
directions explicitly, as in `q50x1x4`. These tags describe the existing run;
renaming a file does not change its contents.

The pinched-hemisphere examples write every accepted continuation state to a
JSONL file while running. On normal completion they also export a two-column
text file containing physical force `P` and inward radial displacement. A new
run with the same theory, mode count, and integration setting replaces the
corresponding previous files.

The asymmetric-plate examples use the same recoverable JSONL format and export
a two-column text curve after normal completion. The arch, cylindrical-panel,
and semicylindrical-shell examples write two-column text paths directly.

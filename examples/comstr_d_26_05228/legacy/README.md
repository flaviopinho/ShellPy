# Legacy nonlinear examples

These files preserve older implementations for comparison and debugging:

- `non_shallow_circular_arch_koiter_numpy.py`: Koiter-Sanders arch variant.
- `clamped_hinged_circular_arch_fsdt6_numpy.py`: tensor-based FSDT6 arch.
- `clamped_semicylindrical_shell_fsdt6_numpy.py`: reduced tensor-based FSDT6 semicylinder.
- `clamped_semicylindrical_shell_fsdt7_eas_numpy.py`: reduced tensor-based FSDT7-EAS semicylinder.

They are not the primary manuscript input files. The maintained examples in
the parent directory use JAX automatic differentiation.

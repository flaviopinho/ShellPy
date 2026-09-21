# Audit of the free-free eigenfunction basis

The `free_free` branch in
[`shellpy/expansions/determine_eigen_functions.py`](../shellpy/expansions/determine_eigen_functions.py)
contains two rigid-body functions, `1` and `x`, followed by alternating cosine
and sine functions. The derivative expression used there is algebraically
correct: for

\[
f(x)=\cos(kx+\phi),
\qquad
f^{(n)}(x)=k^n\cos(kx+\phi+n\pi/2).
\]

The boundary-condition issue is different. For a free Euler–Bernoulli edge the
natural conditions are `f'' = 0` and `f''' = 0`. A sine mode with `k = n*pi`
satisfies `f'' = 0` at both ends but has a nonzero third derivative there; a
cosine mode has the opposite behavior. Consequently the oscillatory modes in
the current `free_free` helper do not satisfy both free-edge conditions. True
free-free beam modes require hyperbolic/trigonometric combinations with roots
of `cosh(k)*cos(k) = 1`, in addition to the two rigid modes.

This is a scientific correction, not a formatting correction. Replacing the
basis would change the Ritz space and therefore requires rerunning and
validating every result that uses an `F-F` direction. The version 1.0 cleanup
therefore leaves the implementation and all saved curves unchanged, while
recording the issue explicitly for the next results campaign. The ordinary
derivative check can be performed without changing any result:

```python
import numpy as np
from shellpy.expansions.determine_eigen_functions import free_free

functions = free_free(maximum_derivative=4, maximum_mode=2)
x = 0.37
np.testing.assert_allclose(functions[(2, 1)](x), np.pi * np.cos(np.pi * x))
```

That check only verifies differentiation of the implemented trigonometric
function; it must not be interpreted as verification of the free-edge natural
boundary conditions.

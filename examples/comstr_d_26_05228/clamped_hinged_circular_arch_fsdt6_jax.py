"""Clamped-hinged circular arch under a concentrated crown force.

Manuscript case: Section 3.2, six-parameter FSDT6 formulation.

Benchmark sources:
- DaDeppo and Schmidt (1975), DOI 10.1115/1.3423736.
- Kreja and Schmidt (2006), DOI 10.1016/j.ijnonlinmec.2005.06.009.

The default model has 20 functions along the arch and one across its width,
giving 80 displacement degrees of freedom. Internal force and tangent are
evaluated with JAX automatic differentiation.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import jax.numpy as jnp
import numpy as np
import sympy as sym

from shellpy import (
    ConstantThickness, MidSurfaceGeometry, RectangularMidSurfaceDomain,
    Shell, xi1_, xi2_,
)
from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.expansions.enriched_cosine_expansion import EnrichedCosineExpansion
from shellpy.fsdt6.load_energy import load_energy
from shellpy.fsdt6_jax import fsdt6_strain_energy_internal_force_tangent_matrix_jax
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import (
    IsotropicHomogeneousLinearElasticMaterial,
)
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.utils import shell_stability_symmetric
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


REFERENCE_PATH = Path(__file__).with_name("references") / (
    "clamped_hinged_circular_arch_kreja_schmidt_2006.csv"
)
RESULTS_PATH = Path(__file__).with_name("results") / (
    "clamped_hinged_circular_arch_fsdt6_jax__m20_q50x1x4.txt"
)

# Reproducible manuscript configuration.  The suffix in RESULTS_PATH records
# the mode count and the three integration subdivision counts (xi1, xi2, z).
MODES = 20
INTEGRATION_X = 50
INTEGRATION_Z = 4
MAX_STEPS = 10000
PLOT_EVERY = 1
DEFORMATION_SCALE = 1.0
NO_ANIMATION = False


def residual(state, internal_force, external_force, force_scale):
    """Return normalized equilibrium equations."""
    force = np.asarray(internal_force(jnp.asarray(state[:-1]))) / force_scale
    return force + external_force * state[-1]


def jacobian(state, force_and_tangent, external_force, force_scale):
    """Return the normalized tangent and external-load column."""
    _, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    return np.column_stack((np.asarray(tangent) / force_scale, external_force))


def residual_and_jacobian(
        state, force_and_tangent, external_force, force_scale):
    """Evaluate normalized force and tangent in one compiled JAX call."""
    force, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    equilibrium = np.asarray(force) / force_scale
    equilibrium += external_force * state[-1]
    continuation_jacobian = np.column_stack((
        np.asarray(tangent) / force_scale, external_force,
    ))
    return equilibrium, continuation_jacobian


def output_results(shell, state):
    """Return and save downward displacement and normalized crown force."""
    fields = shell.displacement_expansion(state[:-1], np.pi / 2, 0.0)
    reciprocal_base = shell.mid_surface_geometry.reciprocal_base(
        np.pi / 2, 0.0
    )
    displacement = sum(fields[i] * reciprocal_base[i] for i in range(3))
    displacement_value = float(-np.asarray(displacement[2]))
    force_value = float(state[-1])
    with RESULTS_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"{displacement_value:.8e}\t{force_value:.8e}\n")
    return (
        displacement_value,
        force_value,
        "Downward crown displacement",
        "Normalized force PR²/EI",
    )


if __name__ == "__main__":
    print(f"Matplotlib backend: {matplotlib.get_backend()}")

    # Geometry and isotropic material properties from the benchmark.
    radius = 1.0
    thickness_value = 3.384e-2
    width = 2.0 * thickness_value
    extra_angle = np.deg2rad(17.5)
    elastic_modulus = 1.0
    poisson_ratio = 0.0
    density = 1.0
    second_moment = width * thickness_value ** 3 / 12.0
    force_scale = elastic_modulus * second_moment / radius ** 2

    domain = RectangularMidSurfaceDomain(
        -extra_angle, np.pi + extra_angle, -width / 2, width / 2
    )
    expansion_size = {
        "u1": (MODES, 1),
        "u2": (0, 0),
        "u3": (MODES, 1),
        "v1": (MODES, 1),
        "v2": (0, 0),
        "v3": (MODES, 1),
    }
    boundary_conditions = {
        "u1": {"xi1": ("S", "S"), "xi2": ("O", "O")},
        "u2": {"xi1": ("S", "S"), "xi2": ("S", "S")},
        "u3": {"xi1": ("S", "C"), "xi2": ("O", "O")},
        "v1": {"xi1": ("F", "S"), "xi2": ("O", "O")},
        "v2": {"xi1": ("S", "S"), "xi2": ("S", "S")},
        "v3": {"xi1": ("F", "S"), "xi2": ("O", "O")},
    }
    displacement_field = EnrichedCosineExpansion(
        expansion_size, domain, boundary_conditions
    )

    position_vector = sym.Matrix([
        -radius * sym.cos(xi1_), xi2_, radius * sym.sin(xi1_),
    ])
    geometry = MidSurfaceGeometry(position_vector)
    thickness = ConstantThickness(thickness_value)
    material = IsotropicHomogeneousLinearElasticMaterial(
        elastic_modulus, poisson_ratio, density
    )
    load = ConcentratedForce(0.0, 0.0, -1.0, np.pi / 2, 0.0)
    shell = Shell(
        geometry, thickness, domain, material, displacement_field, load
    )

    n_dof = displacement_field.number_of_degrees_of_freedom()
    external_force = tensor_derivative(load_energy(shell), 0)
    internal_force, force_and_tangent = (
        fsdt6_strain_energy_internal_force_tangent_matrix_jax(
            shell, INTEGRATION_X, 1, INTEGRATION_Z
        )
    )

    plotter = None
    if not NO_ANIMATION:
        plotter = NonlinearAnalysisPlotter(
            "Downward crown displacement",
            "Normalized force PR²/EI",
            reference=ReferenceCurve.from_file(
                REFERENCE_PATH,
                delimiter=",",
                label="Kreja and Schmidt (2006)",
            ),
            shell=shell,
            grid_shape=(100, 2),
            displacement_scale=DEFORMATION_SCALE,
            update_interval=PLOT_EVERY,
        )
        plotter.set_branch(
            "Branch1", [0.0], [0.0], state=np.zeros(n_dof + 1)
        )

    print("Preparing and compiling the JAX model; this may take several seconds...")
    force_and_tangent(jnp.zeros(n_dof))
    print("JAX model compiled successfully; starting continuation...")
    if plotter is not None:
        plotter.refresh()

    continuation_boundary = np.empty((n_dof + 1, 2))
    continuation_boundary[:-1] = (-1.0e5, 1.0e5)
    continuation_boundary[-1] = (-5.0, 20.0)
    continuation_model = {
        "n": n_dof,
        "p": 1,
        "residue": lambda state, *unused: residual(
            state, internal_force, external_force, force_scale
        ),
        "jacobian": lambda state, *unused: jacobian(
            state, force_and_tangent, external_force, force_scale
        ),
        "evaluate": lambda state, *unused: residual_and_jacobian(
            state, force_and_tangent, external_force, force_scale
        ),
        "stability_check": shell_stability_symmetric,
        "boundary": continuation_boundary,
        "output_function": lambda state, *unused: output_results(shell, state),
        "plotter": plotter,
    }
    continuation = Continuation2(
        continuation_model,
        ContinuationOptions(
            combined_evaluation=True,
            tangent_method="qr",
            jacobian_update_interval=1,
            stability_check_interval=1,
        ),
    )
    continuation.parameters.update({
        "tol1": 1.0e-5,
        "tol2": 1.0e-5,
        "index1": 0,
        "index2": -1,
        "cont_max": MAX_STEPS,
        "h0": 0.1,
        "h_max": 1.0,
        "i_max": 15,
        "i_control": 5,
        "plot_real_time": not NO_ANIMATION,
    })

    initial_state = np.zeros(n_dof + 1)
    _, initial_jacobian = continuation.evaluate(initial_state)
    initial_tangent = continuation.tangent_vector(initial_jacobian)
    if initial_tangent[-1] < 0:
        initial_tangent = -initial_tangent

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as stream:
        stream.write("normalized_displacement\tnormalized_force\n")
    print(f"Saving accepted continuation points to {RESULTS_PATH}")

    continuation.continue_branch(
        initial_state, initial_tangent, 1.0, "Branch1"
    )

    if plotter is not None:
        plotter.show()

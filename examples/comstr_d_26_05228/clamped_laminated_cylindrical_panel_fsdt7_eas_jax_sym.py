"""Snap-through of a clamped laminated cylindrical panel with FSDT7-EAS.

Manuscript case: Section 3.3, seven-parameter FSDT7-EAS formulation.

Benchmark sources:
- Tsai, Palazotto, and Dennis (1991), DOI 10.1016/0168-874X(91)90016-S.
- Kreja and Schmidt (2006), DOI 10.1016/j.ijnonlinmec.2005.06.009.

The model uses one quarter of the symmetric panel. The manuscript retains 12
trial functions in each direction for all six kinematic fields, giving 864
displacement degrees of freedom. The default values reproduce that expansion,
using 12 surface subintervals and 8 through-thickness subintervals.
"""

from pathlib import Path
import os

import matplotlib

if __name__ == "__main__" and "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import sympy as sym
import numpy as np

import jax
import jax.numpy as jnp

from shellpy.materials.laminate_orthotropic_material import Lamina, LaminateOrthotropicMaterial

# Double precision is required for continuation and stability calculations.
jax.config.update("jax_enable_x64", True)

from shellpy.continuationpy import Continuation2, ContinuationOptions
from shellpy.expansions import EnrichedCosineExpansion
from shellpy.fsdt6 import load_energy
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.fsdt7_eas_jax.jax_strain_energy import fsdt7_strain_energy_internal_force_tangent_matrix_jax
from shellpy.numeric_integration.gauss_integral import gauss_weights_simple_integral
from shellpy.utils.residue_jacobian_stability import shell_stability
from shellpy import RectangularMidSurfaceDomain
from shellpy.tensor_derivatives import tensor_derivative
from shellpy.shell_loads.shell_conservative_load import ConcentratedForce
from shellpy import Shell
from shellpy import ConstantThickness
from shellpy import MidSurfaceGeometry, xi1_, xi2_
from shellpy.visualization import NonlinearAnalysisPlotter, ReferenceCurve


ABAQUS_DIRECTORY = Path(__file__).with_name("references") / "abaqus"
ABAQUS_S4R_REFERENCE_PATH = (
    ABAQUS_DIRECTORY / "clamped_laminated_cylindrical_panel_abaqus_s4r.txt"
)
ABAQUS_C3D20_REFERENCE_PATH = (
    ABAQUS_DIRECTORY / "clamped_laminated_cylindrical_panel_abaqus_c3d20.txt"
)
LRT56_REFERENCE_PATH = Path(__file__).with_name(
    "references"
) / "clamped_laminated_cylindrical_panel_lrt56_kreja_schmidt_2006.txt"
RESULTS_PATH = Path(
    os.environ.get(
        "SHELLPY_PANEL_RESULTS_PATH",
        Path(__file__).with_name("results") /
        "clamped_laminated_cylindrical_panel_fsdt7_eas_jax__m12_q12_z8.txt",
    )
)

# Reproducible manuscript configuration.  Keep these values equal to the run
# that produced the checked-in result file.
MODES = int(os.environ.get("SHELLPY_PANEL_MODES", "12"))
INTEGRATION = int(os.environ.get("SHELLPY_PANEL_INTEGRATION", "12"))
INTEGRATION_Z = int(os.environ.get("SHELLPY_PANEL_INTEGRATION_Z", "8"))
MAX_STEPS = 10000
PLOT_EVERY = 1
DEFORMATION_SCALE = 1.0
NO_ANIMATION = True
CHECK_STABILITY = False
TANGENT_METHOD = os.environ.get("SHELLPY_TANGENT_METHOD", "qr")
JACOBIAN_UPDATE_INTERVAL = int(
    os.environ.get("SHELLPY_JACOBIAN_UPDATE_INTERVAL", "1")
)
CHECKPOINT_PATH = os.environ.get("SHELLPY_PANEL_CHECKPOINT_PATH")
RESULTS_FILE = RESULTS_PATH


def residual(state, internal_force, external_force):
    """Return equilibrium equations for displacement and load parameter."""
    force = internal_force(jnp.asarray(state[:-1]))
    return np.asarray(force) + external_force * state[-1]


def jacobian(state, force_and_tangent, external_force):
    """Return the structural tangent with the external-load column."""
    _, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    return np.column_stack((np.asarray(tangent), external_force))


def residual_and_jacobian(state, force_and_tangent, external_force):
    """Evaluate internal force and tangent in one compiled JAX call."""
    force, tangent = force_and_tangent(jnp.asarray(state[:-1]))
    equilibrium = np.asarray(force) + external_force * state[-1]
    return equilibrium, np.column_stack((np.asarray(tangent), external_force))


def stability_not_requested(state, jacobian, model, *args):
    """Skip the eigenvalue calculation when only the equilibrium path is needed."""
    del state, jacobian, model, args
    return 1.0, "unchecked"


def save_checkpoint(
    *, state, tangent, direction, next_step, point_index, branch_name
):
    """Atomically persist everything needed to resume the continuation."""
    if CHECKPOINT_PATH is None:
        return
    checkpoint = Path(CHECKPOINT_PATH)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_name(checkpoint.name + ".tmp.npz")
    np.savez(
        temporary,
        state=np.asarray(state),
        tangent=np.asarray(tangent),
        direction=float(direction),
        next_step=float(next_step),
        point_index=int(point_index),
        branch_name=str(branch_name),
    )
    os.replace(temporary, checkpoint)


def trim_result_to_checkpoint(results_path, point_index):
    """Discard a possible uncheckpointed trailing line after an interruption."""
    path = Path(results_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint exists but result file is missing: {path}"
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    expected_lines = int(point_index) + 1
    if len(lines) < expected_lines:
        raise RuntimeError(
            f"Result file has {len(lines) - 1} points, but checkpoint expects "
            f"{point_index}."
        )
    path.write_text(
        "\n".join(lines[:expected_lines]) + "\n", encoding="utf-8"
    )


def output_results(shell, xi1, xi2, x, *args, results_path=RESULTS_PATH):
    """Return the monitored displacement and append the accepted point."""
    u = x[:-1]
    p = x[-1]

    U = shell.displacement_expansion(u, xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    U_vec = U[0] * N1 + U[1] * N2 + U[2] * N3

    # Save each accepted continuation point for later comparisons.
    u_z = float(-U_vec[2])
    p_val = float(p)
    with Path(results_path).open("a", encoding="utf-8") as f:
        f.write(f"{u_z:.8e}\t{p_val:.8e}\n")
    return -U_vec[2], p, "u_z", "P"


def load_lrt56_reference(path=LRT56_REFERENCE_PATH):
    """Read the LRT56 curve stored with decimal commas."""
    coordinates = []
    with Path(path).open(encoding="utf-8") as reference_file:
        for line_number, line in enumerate(reference_file, start=1):
            fields = line.strip().split(", ")
            if len(fields) != 2:
                raise ValueError(
                    f"Invalid paper reference at line {line_number}: {line.rstrip()}"
                )
            coordinates.append([float(value.replace(",", ".")) for value in fields])
    data = np.asarray(coordinates)
    return ReferenceCurve(
        data[:, 0], data[:, 1], label="Kreja and Schmidt (2006), LRT56",
        color="purple", linestyle="-.", marker="s", markersize=3,
    )


if __name__ == "__main__":
    # Four Gauss points are used in every integration subinterval.
    integration_x = integration_y = INTEGRATION
    integration_z = INTEGRATION_Z
    gauss_points_surface = 4 * INTEGRATION
    gauss_points_thickness = 4 * INTEGRATION_Z
    print(
        "Integration grid: %d x %d surface subintervals and %d thickness "
        "subintervals, with 4 Gauss points per subinterval (%d x %d x %d "
        "points)."
        % (INTEGRATION, INTEGRATION, INTEGRATION_Z,
           gauss_points_surface, gauss_points_surface,
           gauss_points_thickness)
    )

    R = 12.0
    L = 5.5
    beta = 0.5
    h = 0.04
    t_ply = 1 / 4

    E11 = 20.46e6
    E22 = 4.092e6
    nu12 = 0.313
    G12 = 2.53704e6
    G13 = 2.53704e6
    G23 = 1.26852e6
    density = 1.0

    # Use physical load units directly (lb). Continuation parameter p is then load in lb.
    load = ConcentratedForce(0.0, 0.0, -1.0 / 4, 0, 0.0)

    rectangular_domain = RectangularMidSurfaceDomain(0, 1, 0, beta)

    # Displacement expansion and boundary conditions.
    n_modes = MODES
    expansion_size = {f"u{i}": (n_modes, n_modes) for i in range(1, 4)}
    expansion_size.update({f"v{i}": (n_modes, n_modes) for i in range(1, 4)})

    boundary_conditions = {
        "u1": {"xi1": ("S", "F"), "xi2": ("F", "S")},
        "u2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
        "u3": {"xi1": ("FC", "F"), "xi2": ("FC", "C")},
        "v1": {"xi1": ("S", "F"), "xi2": ("F", "S")},
        "v2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
        "v3": {"xi1": ("F", "F"), "xi2": ("F", "S")}
    }

    displacement_field = EnrichedCosineExpansion(expansion_size, rectangular_domain, boundary_conditions)
    eas_field = EasExpansion({"eas": (n_modes, n_modes)}, rectangular_domain,
                             {"eas": {"xi1": ("F", "F"), "xi2": ("F", "F")}})

    # Shell geometry.
    R_sym = sym.Matrix([xi1_ * L, R * sym.sin(xi2_), R * sym.cos(xi2_)])
    mid_surface_geometry = MidSurfaceGeometry(R_sym)
    thickness = ConstantThickness(h)

    ply_0 = Lamina(E_11=E11, E_22=E22, E_33=E22,
                   nu_12=nu12, nu_13=nu12, nu_23=nu12,
                   G_12=G12, G_13=G13, G_23=G23,
                   density=density, angle=0.0, thickness=t_ply)
    ply_90 = Lamina(E_11=E11, E_22=E22, E_33=E22,
                    nu_12=nu12, nu_13=nu12, nu_23=nu12,
                    G_12=G12, G_13=G13, G_23=G23,
                    density=density, angle=np.pi / 2.0, thickness=t_ply)

    material = LaminateOrthotropicMaterial([ply_0, ply_90, ply_0, ply_90, ply_90, ply_0, ply_90, ply_0],
                                           ConstantThickness(h))

    shell = Shell(mid_surface_geometry, thickness, rectangular_domain, material, displacement_field, load)

    U_ext = load_energy(shell)
    F_ext = tensor_derivative(U_ext, 0)

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    n = displacement_field.number_of_degrees_of_freedom()
    p = 1

    print("Preparing and compiling the JAX model; this may take several seconds...")
    internal_force, force_and_tangent = fsdt7_strain_energy_internal_force_tangent_matrix_jax(
        shell, eas_field, integration_x, integration_y, integration_z,
        gauss_weights_simple_integral,
    )

    # Compile the internal-force kernel before continuation starts.
    force_and_tangent(jnp.zeros(n_dof))
    print("JAX model compiled successfully; starting continuation...")

    residue = lambda state, *unused: residual(state, internal_force, F_ext)
    tangent_matrix = lambda state, *unused: jacobian(
        state, force_and_tangent, F_ext
    )
    evaluate = lambda state, *unused: residual_and_jacobian(
        state, force_and_tangent, F_ext
    )
    stability = shell_stability
    output = lambda u, *args: output_results(
        shell, 0, 0, u, *args, results_path=RESULTS_FILE
    )
    references = [
        ReferenceCurve.from_file(
            ABAQUS_S4R_REFERENCE_PATH,
            label="Abaqus S4R (this work)", color="green", linestyle="--",
        ),
        ReferenceCurve.from_file(
            ABAQUS_C3D20_REFERENCE_PATH,
            label="Abaqus C3D20 (this work)", color="tab:orange",
            linestyle=":", marker="^", markersize=3,
        ),
        load_lrt56_reference(),
    ]
    plotter = None
    if not NO_ANIMATION:
        plotter = NonlinearAnalysisPlotter(
            "u_z", "P", reference=references, shell=shell,
            grid_shape=(50, 50),
            displacement_scale=DEFORMATION_SCALE,
            update_interval=PLOT_EVERY,
        )

    continuation_boundary = np.zeros((n + p, 2))
    continuation_boundary[:-1, 0] = -100000
    continuation_boundary[:-1, 1] = 100000
    continuation_boundary[-1, 0] = -0.1
    continuation_boundary[-1, 1] = 300

    continuation_model = {'n': n,
                          'p': 1,
                          'residue': residue,
                          'jacobian': tangent_matrix,
                          'evaluate': evaluate,
                          'stability_check': (
                              stability if CHECK_STABILITY
                              else stability_not_requested
                          ),
                          'boundary': continuation_boundary,
                          'output_function': output,
                          'checkpoint_function': (
                              save_checkpoint if CHECKPOINT_PATH else None
                          ),
                          'plotter': plotter}

    continuation = Continuation2(
        continuation_model,
        ContinuationOptions(
            combined_evaluation=True,
            tangent_method=TANGENT_METHOD,
            jacobian_update_interval=JACOBIAN_UPDATE_INTERVAL,
            stability_check_interval=1,
        ),
    )

    # Continuation tolerances and step controls.
    continuation.parameters['tol1'] = 1e-7
    continuation.parameters['tol2'] = 1e-7
    continuation.parameters['index1'] = 0
    continuation.parameters['index2'] = -1
    continuation.parameters['cont_max'] = MAX_STEPS
    continuation.parameters['plot_real_time'] = not NO_ANIMATION

    continuation.parameters['i_control'] = 5

    continuation.parameters['h0'] = 50
    continuation.parameters['h_max'] = 1000
    continuation.parameters['jacobian_corrector'] = True

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(CHECKPOINT_PATH) if CHECKPOINT_PATH else None
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            u0 = np.asarray(saved["state"])
            t0 = np.asarray(saved["tangent"])
            w0 = float(saved["direction"])
            next_step = float(saved["next_step"])
            point_index = int(saved["point_index"])
        trim_result_to_checkpoint(RESULTS_FILE, point_index)
        continuation.parameters['h0'] = next_step
        continuation.parameters['step_offset'] = point_index
        print(
            "-------- Resuming from checkpoint at point "
            f"{point_index}: {checkpoint}. --------"
        )
    else:
        u0 = np.zeros(continuation_model['n'] + continuation_model['p'])
        u0[-1] = 0.01
        _, J0 = continuation.evaluate(u0)
        t0 = continuation.tangent_vector(J0)
        w0 = 1
        with RESULTS_FILE.open("w", encoding="utf-8") as f:
            f.write("displacement_uz\tload_P\n")
        print(
            "-------- Results file initialized; saving each accepted point to "
            f"{RESULTS_FILE}. --------"
        )

    continuation.continue_branch(u0, t0, w0, 'Branch1')

    if plotter is not None:
        plotter.show()

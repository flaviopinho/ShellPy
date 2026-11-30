import jax
import jax.numpy as jnp
import numpy as np

from ..fsdt6.shear_correction_factor import shear_correction_factor
from ..shell import Shell
from ..fsdt6.constitutive_matrix_in_shell_frame import constitutive_matrix_in_shell_frame
from ..fsdt7_eas.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame
from ..fsdt7_eas.enhanced_assumed_strain import enhanced_assumed_strain_full
from .jax_strain_vector import fsdt7_total_strain_vector_jax
from ..numeric_integration.default_integral_division import n_integral_default_x, n_integral_default_y, \
    n_integral_default_z
from ..numeric_integration.gauss_integral import gauss_weights_simple_integral
from ..numeric_integration.integral_weights import double_integral_weights

jax.config.update("jax_enable_x64", True)


# ====================================================================
# FUNÇÕES GLOBAIS COMPILADAS (Evita Recompilação por Elemento)
# ====================================================================

def compute_total_strain_energy(u_vec, alpha_vec, j_Phi, j_dPhi, j_Phi_alpha,
                                j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1,
                                j_Christoffel, j_curvature, j_g_contra):
    U = jnp.einsum('n, ni... -> i...', u_vec, j_Phi)
    dU = jnp.einsum('n, nid... -> id...', u_vec, j_dPhi)

    u_phys, v_phys = U[0:3], U[3:6]
    du_phys, dv_phys = dU[0:3], dU[3:6]

    mu = jnp.einsum('n, n... -> ...', alpha_vec, j_Phi_alpha[:, 0])

    eps0, eps1, eps2 = fsdt7_total_strain_vector_jax(
        u_phys, du_phys, v_phys, dv_phys,
        j_Christoffel, j_curvature, j_g_contra
    )

    eps1 = eps1.at[2].add(mu)

    L0 = (jnp.einsum('ijxy, jxy->ixy', j_C0, eps0) +
          jnp.einsum('ijxy, jxy->ixy', j_C1, eps1) +
          jnp.einsum('ijxy, jxy->ixy', j_C2, eps2))

    L1 = (jnp.einsum('ijxy, jxy->ixy', j_C1, eps0) +
          jnp.einsum('ijxy, jxy->ixy', j_C2, eps1) +
          jnp.einsum('ijxy, jxy->ixy', j_C3, eps2))

    L2 = (jnp.einsum('ijxy, jxy->ixy', j_C2, eps0) +
          jnp.einsum('ijxy, jxy->ixy', j_C3, eps1) +
          jnp.einsum('ijxy, jxy->ixy', j_C4, eps2))

    energy = 0.5 * (jnp.einsum('ixy, ixy, xy->', L0, eps0, j_Wxy1) +
                    jnp.einsum('ixy, ixy, xy->', L1, eps1, j_Wxy1) +
                    jnp.einsum('ixy, ixy, xy->', L2, eps2, j_Wxy1))
    return energy


@jax.jit
def eval_K_aa(u_zero, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel,
              j_curvature, j_g_contra):
    return jax.hessian(compute_total_strain_energy, argnums=1)(
        u_zero, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel,
        j_curvature, j_g_contra
    )


@jax.jit
def eval_internal_force(u_dof, inv_K_aa_const, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4,
                        j_Wxy1, j_Christoffel, j_curvature, j_g_contra):
    # Condensação estática do EAS rápida usando K_aa pré-calculado
    F_alpha_raw = jax.grad(compute_total_strain_energy, argnums=1)(
        u_dof, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel, j_curvature,
        j_g_contra
    )
    alpha_eq = -jnp.dot(inv_K_aa_const, F_alpha_raw)

    F_int_condensed = jax.grad(compute_total_strain_energy, argnums=0)(
        u_dof, alpha_eq, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel, j_curvature,
        j_g_contra
    )
    return F_int_condensed


@jax.jit
def eval_force_and_tangent(u_dof, inv_K_aa_const, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4,
                           j_Wxy1, j_Christoffel, j_curvature, j_g_contra):
    F_alpha_raw = jax.grad(compute_total_strain_energy, argnums=1)(
        u_dof, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel, j_curvature,
        j_g_contra
    )
    alpha_eq = -jnp.dot(inv_K_aa_const, F_alpha_raw)

    # Derivadas focadas em `u` (Evita a Hessiana em bloco completa K_uu, K_ua, K_au, K_aa)
    grad_u_func = jax.grad(compute_total_strain_energy, argnums=0)
    F_int_condensed = grad_u_func(
        u_dof, alpha_eq, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel, j_curvature,
        j_g_contra
    )

    K_uu = jax.hessian(compute_total_strain_energy, argnums=0)(
        u_dof, alpha_eq, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel, j_curvature,
        j_g_contra
    )

    K_ua = jax.jacfwd(grad_u_func, argnums=1)(
        u_dof, alpha_eq, j_Phi, j_dPhi, j_Phi_alpha, j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1, j_Christoffel, j_curvature,
        j_g_contra
    )
    K_au = K_ua.T

    # Condensação final usando apenas multiplicações
    K_tan_condensed = K_uu - jnp.dot(K_ua, jnp.dot(inv_K_aa_const, K_au))

    return F_int_condensed, K_tan_condensed


def fsdt7_strain_energy_internal_force_tangent_matrix_jax(shell: Shell, eas_field,
                                                          n_x=n_integral_default_x,
                                                          n_y=n_integral_default_y,
                                                          n_z=n_integral_default_z,
                                                          integral_method=gauss_weights_simple_integral,
                                                          include_jvp=False,
                                                          shear_correction_factors=None):
    # ====================================================================
    # --- 1. PRE-PROCESSAMENTO (NumPy - Executado na inicialização) ---
    # ====================================================================

    xi1, xi2, Wxy = double_integral_weights(shell.mid_surface_domain, n_x, n_y, integral_method)
    h = shell.thickness(xi1, xi2)
    xi3, Wz = integral_method((-h / 2, h / 2), n_z)

    n_xy = np.shape(xi1)
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    n_alpha = eas_field.number_of_degrees_of_freedom()

    sqrtG = shell.mid_surface_geometry.sqrtG(xi1, xi2)
    det_shifter_tensor = shell.mid_surface_geometry.determinant_shifter_tensor(xi1, xi2, xi3)
    Wxy1 = sqrtG * Wxy

    C_material = np.copy(
        constitutive_matrix_in_material_frame(shell.mid_surface_geometry, shell.material, (xi1, xi2, xi3)))
    if C_material.ndim == 2:
        C_material = np.einsum('ij, xyz->ijxyz', C_material, xi3 ** 0)

    if shear_correction_factors is None:
        kappa_x, kappa_y, kappa_xy = shear_correction_factor(
            C_material, xi3, Wz, det_shifter_tensor
        )
    else:
        if len(shear_correction_factors) != 3:
            raise ValueError(
                "shear_correction_factors must contain kappa_x, kappa_y, "
                "and kappa_xy"
            )
        kappa_x, kappa_y, kappa_xy = (
            np.full(n_xy, float(value))
            for value in shear_correction_factors
        )
    C_material[4, 4] = np.einsum('xyz, xy->xyz', C_material[4, 4], kappa_x)
    C_material[3, 3] = np.einsum('xyz, xy->xyz', C_material[3, 3], kappa_y)
    C_material[3, 4] = np.einsum('xyz, xy->xyz', C_material[3, 4], kappa_xy)
    C_material[4, 3] = np.einsum('xyz, xy->xyz', C_material[4, 3], kappa_xy)

    C = constitutive_matrix_in_shell_frame(shell.mid_surface_geometry, C_material, (xi1, xi2, xi3))

    detWz = det_shifter_tensor * Wz
    C0 = np.einsum('ijxyz, xyz->ijxy', C, xi3 ** 0 * detWz, optimize=True)
    C1 = np.einsum('ijxyz, xyz->ijxy', C, xi3 ** 1 * detWz, optimize=True)
    C2 = np.einsum('ijxyz, xyz->ijxy', C, xi3 ** 2 * detWz, optimize=True)
    C3 = np.einsum('ijxyz, xyz->ijxy', C, xi3 ** 3 * detWz, optimize=True)
    C4 = np.einsum('ijxyz, xyz->ijxy', C, xi3 ** 4 * detWz, optimize=True)

    Phi = np.zeros((n_dof, 6) + n_xy)
    dPhi = np.zeros((n_dof, 6, 2) + n_xy)
    for n in range(n_dof):
        Phi[n] = shell.displacement_expansion.shape_function(n, xi1, xi2)
        dPhi[n] = shell.displacement_expansion.shape_function_first_derivatives(n, xi1, xi2)

    Phi_alpha = enhanced_assumed_strain_full(eas_field, (xi1, xi2, xi3), Wxy1, detWz)

    # Extrai geometria pre-computada (Substitui as chamadas internas no JAX)
    Christoffel = shell.mid_surface_geometry.christoffel_symbols(xi1, xi2)
    curvature_mixed = shell.mid_surface_geometry.curvature_tensor_mixed_components(xi1, xi2)
    g_contra = shell.mid_surface_geometry.metric_tensor_contravariant_components_extended(xi1, xi2)

    # ====================================================================
    # --- 2. CONVERSÃO JAX E CÁLCULO DE CONSTANTES DE ELEMENTO ---
    # ====================================================================
    j_Phi, j_dPhi = jnp.array(Phi), jnp.array(dPhi)
    j_Phi_alpha = jnp.array(Phi_alpha)
    j_C0, j_C1, j_C2, j_C3, j_C4 = jnp.array(C0), jnp.array(C1), jnp.array(C2), jnp.array(C3), jnp.array(C4)
    j_Wxy1 = jnp.array(Wxy1)
    j_Christoffel = jnp.array(Christoffel)
    j_curvature = jnp.array(curvature_mixed)
    j_g_contra = jnp.array(g_contra)

    u_zero = jnp.zeros(n_dof)
    alpha_zero = jnp.zeros(n_alpha)

    # Calcula a rigidez do EAS (K_aa) que é CONSTANTE uma única vez
    K_aa_const = eval_K_aa(
        u_zero, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha,
        j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1,
        j_Christoffel, j_curvature, j_g_contra
    )
    inv_K_aa_const = jnp.linalg.inv(K_aa_const)

    # ====================================================================
    # --- 3. RETORNO DE CLOSURES (Leves e prontas para uso) ---
    # ====================================================================
    def get_internal_force(u_dof):
        return eval_internal_force(
            u_dof, inv_K_aa_const, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha,
            j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1,
            j_Christoffel, j_curvature, j_g_contra
        )

    def get_internal_force_and_tangent_matrix(u_dof):
        return eval_force_and_tangent(
            u_dof, inv_K_aa_const, alpha_zero, j_Phi, j_dPhi, j_Phi_alpha,
            j_C0, j_C1, j_C2, j_C3, j_C4, j_Wxy1,
            j_Christoffel, j_curvature, j_g_contra
        )

    if include_jvp:
        @jax.jit
        def get_tangent_product(u_dof, direction):
            return jax.jvp(get_internal_force, (u_dof,), (direction,))[1]

        return (get_internal_force, get_internal_force_and_tangent_matrix,
                get_tangent_product)

    return get_internal_force, get_internal_force_and_tangent_matrix

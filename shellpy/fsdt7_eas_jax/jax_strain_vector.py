import jax
import jax.numpy as jnp
import numpy as np

# Garantir precisão dupla (Crítico para a estabilidade numérica em elementos finitos)
jax.config.update("jax_enable_x64", True)


def fsdt7_total_strain_vector_jax(u_phys, du_phys, v_phys, dv_phys,
                                  C, curvature_mixed, g_contra):
    """
    Computa o vetor de deformação total (linear + não-linear) usando JAX.
    A geometria da superfície média agora é passada diretamente como matrizes (arrays)
    para evitar recompilações desnecessárias no JIT.
    """

    def to_voigt_jax(eps):
        """
        Função auxiliar para converter o tensor 3x3 para vetor Voigt 6x1.
        """
        return jnp.stack([
            eps[0, 0],
            eps[1, 1],
            eps[2, 2],
            eps[1, 2] + eps[2, 1],
            eps[0, 2] + eps[2, 0],
            eps[0, 1] + eps[1, 0]
        ], axis=0)

    # Derivadas covariantes
    dcu = du_phys - jnp.einsum('jia..., j...->ia...', C, u_phys)
    dcv = dv_phys - jnp.einsum('jia..., j...->ia...', C, v_phys)

    shape = dcu.shape[2:]

    # =========================================================================
    # 1. DEFORMAÇÕES LINEARES (FSDT6/7 Kinematics)
    # =========================================================================
    eps0_lin = jnp.zeros((3, 3) + shape)
    eps1_lin = jnp.zeros((3, 3) + shape)
    eps2_lin = jnp.zeros((3, 3) + shape)

    # --- epsilon0 ---
    eps0_lin = eps0_lin.at[0:2, 0:2].set(
        0.5 * (dcu[0:2, 0:2] + jnp.swapaxes(dcu[0:2, 0:2], 0, 1))
    )
    eps0_lin = eps0_lin.at[0:2, 2].set(
        0.5 * (dcu[2, 0:2] + v_phys[0:2])
    )
    eps0_lin = eps0_lin.at[2, 0:2].set(eps0_lin[0:2, 2])
    eps0_lin = eps0_lin.at[2, 2].set(v_phys[2])

    # --- epsilon1 ---
    eps1_lin = eps1_lin.at[0:2, 0:2].set(
        0.5 * (dcv[0:2, 0:2] + jnp.swapaxes(dcv[0:2, 0:2], 0, 1))
    )
    upsilon_dcu = 0.5 * (
            jnp.einsum('oa..., ob...->ab...', curvature_mixed, dcu[0:2, 0:2]) +
            jnp.einsum('ob..., oa...->ab...', curvature_mixed, dcu[0:2, 0:2])
    )
    eps1_lin = eps1_lin.at[0:2, 0:2].add(upsilon_dcu)
    eps1_lin = eps1_lin.at[0:2, 2].set(0.5 * dv_phys[2, 0:2])
    eps1_lin = eps1_lin.at[2, 0:2].set(eps1_lin[0:2, 2])

    # --- epsilon2 ---
    upsilon_dcv = 0.5 * (
            jnp.einsum('oa..., ob...->ab...', curvature_mixed, dcv[0:2, 0:2]) +
            jnp.einsum('ob..., oa...->ab...', curvature_mixed, dcv[0:2, 0:2])
    )
    eps2_lin = eps2_lin.at[0:2, 0:2].set(upsilon_dcv)

    # =========================================================================
    # 2. DEFORMAÇÕES NÃO-LINEARES (Green-Lagrange)
    # =========================================================================
    eps0_nl = jnp.zeros((3, 3) + shape)
    eps1_nl = jnp.zeros((3, 3) + shape)
    eps2_nl = jnp.zeros((3, 3) + shape)

    # OTIMIZAÇÃO: Pré-computando as contrações pesadas (O(N^4) -> O(N^3))
    temp_dcu_g = jnp.einsum('oa..., ot... -> at...', dcu, g_contra)
    temp_dcv_g = jnp.einsum('oa..., ot... -> at...', dcv, g_contra)
    temp_v_g = jnp.einsum('t..., ot... -> o...', v_phys, g_contra)
    temp_g_v = jnp.einsum('ot..., t... -> o...', g_contra, v_phys)

    # --- epsilon0_nl ---
    eps0_nl = eps0_nl.at[0:2, 0:2].set(
        0.5 * jnp.einsum('at..., tb... -> ab...', temp_dcu_g, dcu)
    )
    eps0_nl = eps0_nl.at[2, 0:2].set(
        0.5 * jnp.einsum('o..., ob... -> b...', temp_v_g, dcu)
    )
    eps0_nl = eps0_nl.at[0:2, 2].set(
        0.5 * jnp.einsum('ob..., o... -> b...', dcu, temp_g_v)
    )
    eps0_nl = eps0_nl.at[2, 2].set(
        0.5 * jnp.einsum('o..., o... -> ...', v_phys, temp_g_v)
    )

    # --- epsilon1_nl ---
    eps1_nl = eps1_nl.at[0:2, 0:2].set(
        0.5 * jnp.einsum('at..., tb... -> ab...', temp_dcu_g, dcv) +
        0.5 * jnp.einsum('at..., tb... -> ab...', temp_dcv_g, dcu)
    )
    eps1_nl = eps1_nl.at[2, 0:2].set(
        0.5 * jnp.einsum('o..., ob... -> b...', temp_v_g, dcv)
    )
    eps1_nl = eps1_nl.at[0:2, 2].set(
        0.5 * jnp.einsum('ob..., o... -> b...', dcv, temp_g_v)
    )

    # --- epsilon2_nl ---
    eps2_nl = eps2_nl.at[0:2, 0:2].set(
        0.5 * jnp.einsum('at..., tb... -> ab...', temp_dcv_g, dcv)
    )

    # =========================================================================
    # 3. COMBINAÇÃO E VOIGT
    # =========================================================================
    eps0_total = to_voigt_jax(eps0_lin + eps0_nl)
    eps1_total = to_voigt_jax(eps1_lin + eps1_nl)
    eps2_total = to_voigt_jax(eps2_lin + eps2_nl)

    return eps0_total, eps1_total, eps2_total
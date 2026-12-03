"""Pós-processamento independente, sem alterar o modelo LF/HF ou o vetor U.

Este módulo existe em paralelo a ``determinar_saida.py`` para permitir a
validação dos esforços antes de substituir o procedimento usado na produção.
"""

import numpy as np
from numpy.polynomial.legendre import Legendre

from shellpy.displacement_expansion import displacement_field_index
from shellpy.fsdt6.constitutive_matrix_in_shell_frame import constitutive_matrix_in_shell_frame
from shellpy.fsdt6.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame
from shellpy.fsdt6.shear_correction_factor import shear_correction_factor
from shellpy.fsdt6.transformation_matrix import transformation_matrix
from shellpy.displacement_covariant_derivative import displacement_first_covariant_derivatives
from shellpy.fsdt7_eas.enhanced_assumed_strain import enhanced_assumed_strain
from shellpy.numeric_integration.gauss_integral import gauss_weights_simple_integral
from shellpy.numeric_integration.integral_weights import double_integral_weights
from shellpy.voigt import symmetric_tensor_to_voigt


def _deformacoes_lineares_totais(shell, u, xi1, xi2):
    """Avalia as deformacoes do campo total sem alterar os coeficientes de ``u``.

    A deformacao linear e uma operacao linear. Portanto, somar primeiro as
    funcoes de base ponderadas por ``u`` e derivar o campo resultante e
    rigorosamente equivalente a somar a deformacao de cada grau de liberdade.
    A primeira forma evita repetir centenas de vezes as mesmas grandezas
    geometricas e torna o pos-processamento de todos os casos viavel.
    """
    expansion = shell.displacement_expansion
    n_dof = expansion.number_of_degrees_of_freedom()
    if len(u) != n_dof:
        raise ValueError(f"U possui {len(u)} termos, mas o modelo possui {n_dof} DOFs")

    spatial_shape = np.shape(xi1)
    field = np.zeros((expansion.number_of_fields(),) + spatial_shape)
    field_derivatives = np.zeros((expansion.number_of_fields(), 2) + spatial_shape)

    # A expansao e um produto tensorial. Avaliar diretamente sua equacao evita
    # alocar, para cada DOF, vetores quase inteiramente nulos de seis campos.
    for coefficient, (field_name, mode1, mode2) in zip(u, expansion._mapping):
        component = displacement_field_index[field_name]
        field[component] += coefficient * expansion._equations(
            xi1, xi2, field_name, mode1, mode2, 0, 0
        )
        field_derivatives[component, 0] += coefficient * expansion._equations(
            xi1, xi2, field_name, mode1, mode2, 1, 0
        )
        field_derivatives[component, 1] += coefficient * expansion._equations(
            xi1, xi2, field_name, mode1, mode2, 0, 1
        )

    displacement = field[0:3]
    director = field[3:6]
    displacement_derivatives = field_derivatives[0:3]
    director_derivatives = field_derivatives[3:6]

    displacement_covariant = displacement_first_covariant_derivatives(
        shell.mid_surface_geometry,
        displacement,
        displacement_derivatives,
        xi1,
        xi2,
    )
    director_covariant = displacement_first_covariant_derivatives(
        shell.mid_surface_geometry,
        director,
        director_derivatives,
        xi1,
        xi2,
    )
    curvature = shell.mid_surface_geometry.curvature_tensor_mixed_components(xi1, xi2)

    epsilon0 = np.zeros((3, 3) + spatial_shape)
    epsilon1 = np.zeros((3, 3) + spatial_shape)
    epsilon2 = np.zeros((3, 3) + spatial_shape)

    epsilon0[0:2, 0:2] = 0.5 * (
        displacement_covariant[0:2, 0:2]
        + np.swapaxes(displacement_covariant, 0, 1)[0:2, 0:2]
    )
    epsilon0[0:2, 2] = 0.5 * (
        displacement_covariant[2, 0:2] + director[0:2]
    )
    epsilon0[2, 0:2] = epsilon0[0:2, 2]
    epsilon0[2, 2] = director[2]

    epsilon1[0:2, 0:2] = 0.5 * (
        director_covariant[0:2, 0:2]
        + np.swapaxes(director_covariant, 0, 1)[0:2, 0:2]
    )
    epsilon1[0:2, 0:2] += 0.5 * (
        np.einsum(
            "oa...,ob...->ab...",
            curvature,
            displacement_covariant[0:2, 0:2],
        )
        + np.einsum(
            "ob...,oa...->ab...",
            curvature,
            displacement_covariant[0:2, 0:2],
        )
    )
    epsilon1[0:2, 2] = 0.5 * director_derivatives[2, 0:2]
    epsilon1[2, 0:2] = epsilon1[0:2, 2]

    epsilon2[0:2, 0:2] = 0.5 * (
        np.einsum(
            "oa...,ob...->ab...",
            curvature,
            director_covariant[0:2, 0:2],
        )
        + np.einsum(
            "ob...,oa...->ab...",
            curvature,
            director_covariant[0:2, 0:2],
        )
    )

    return tuple(
        symmetric_tensor_to_voigt(epsilon)
        for epsilon in (epsilon0, epsilon1, epsilon2)
    )


def _campo_eas(eas_field, xi1, xi2):
    """Avalia a base EAS por operacoes vetorizadas, sem alterar suas funcoes."""
    mapping = eas_field._mapping
    radial_modes = sorted({mode1 for _, mode1, _ in mapping})
    circumferential_modes = sorted({mode2 for _, _, mode2 in mapping})

    radial_edge = eas_field._edges["xi1"]
    radial_coordinate = 2 * (xi1 - radial_edge[0]) / (
        radial_edge[1] - radial_edge[0]
    ) - 1
    radial = {
        mode: Legendre.basis(mode)(radial_coordinate) for mode in radial_modes
    }

    theta_edge = eas_field._edges["xi2"]
    theta_length = theta_edge[1] - theta_edge[0]
    circumferential = {}
    for mode in circumferential_modes:
        harmonic = (mode + 1) // 2
        omega = 2 * np.pi * harmonic / theta_length
        phase = (mode % 2) * np.pi / 2
        circumferential[mode] = np.cos(omega * xi2 - phase)

    return np.stack(
        [radial[mode1] * circumferential[mode2] for _, mode1, mode2 in mapping]
    )[:, np.newaxis]


def _momentos_constitutivos(shell, xi1, xi2, n_z):
    """Integra C, zC, ..., z⁴C pela espessura."""
    h = shell.thickness(xi1, xi2)
    xi3, wz = gauss_weights_simple_integral((-h / 2, h / 2), n_z)
    det_shifter = shell.mid_surface_geometry.determinant_shifter_tensor(xi1, xi2, xi3)
    c_material = constitutive_matrix_in_material_frame(
        shell.mid_surface_geometry, shell.material, (xi1, xi2, xi3)
    )
    if c_material.ndim == 2:
        c_material = np.einsum("ij,xyz->ijxyz", c_material, xi3**0)

    kappa_1, kappa_2, kappa_12 = shear_correction_factor(
        c_material, xi3, wz, det_shifter
    )
    c_material[4, 4] = np.einsum("xyz,xy->xyz", c_material[4, 4], kappa_1)
    c_material[3, 3] = np.einsum("xyz,xy->xyz", c_material[3, 3], kappa_2)
    c_material[3, 4] = np.einsum("xyz,xy->xyz", c_material[3, 4], kappa_12)
    c_material[4, 3] = np.einsum("xyz,xy->xyz", c_material[4, 3], kappa_12)

    c_shell = constitutive_matrix_in_shell_frame(
        shell.mid_surface_geometry, c_material, (xi1, xi2, xi3)
    )
    return tuple(
        np.einsum(
            "ijxyz,xyz->ijxy",
            c_shell,
            xi3**power * det_shifter * wz,
            optimize=True,
        )
        for power in range(5)
    )


def _momentos_constitutivos_axisimetricos(shell, xi1, xi2, n_z):
    """Momentos constitutivos na malha 2D de uma casca de revolucao isotropica.

    No modelo de bi-fidelidade, geometria, espessura e propriedades das camadas
    independem de theta. As componentes na base local da casca tambem independem
    de theta. Avaliamos, portanto, um unico meridiano e apenas replicamos os
    valores ao longo da quadratura circunferencial. Isto reduz as inversoes
    geometricas sem reduzir a ordem de integracao usada na recuperacao EAS.
    """
    if xi1.ndim != 2 or xi2.ndim != 2 or xi1.shape != xi2.shape:
        return _momentos_constitutivos(shell, xi1, xi2, n_z)

    # Duas colunas evitam que a implementacao legada da quadratura em z
    # elimine a dimensao espacial singleton com ``squeeze``.
    meridian_xi1 = np.repeat(xi1[:, :1], 2, axis=1)
    meridian_xi2 = np.zeros_like(meridian_xi1)
    meridian_moments = _momentos_constitutivos(
        shell, meridian_xi1, meridian_xi2, n_z
    )
    return tuple(
        np.repeat(moment[:, :, :, :1], xi2.shape[1], axis=3)
        for moment in meridian_moments
    )


def recuperar_parametros_eas(shell, eas_field, u, integracao):
    """Recupera alpha = -A⁻¹BU, eliminado na condensação da rigidez."""
    n_x, n_y, n_z = integracao
    xi1, xi2, wxy = double_integral_weights(
        shell.mid_surface_domain, n_x, n_y, gauss_weights_simple_integral
    )
    w_area = shell.mid_surface_geometry.sqrtG(xi1, xi2) * wxy
    _, c1, c2, c3, _ = _momentos_constitutivos_axisimetricos(
        shell, xi1, xi2, n_z
    )
    # Mesma base retornada por enhanced_assumed_strain, avaliada de forma
    # vetorizada. A implementacao generica usa np.vectorize em cada modo.
    mu = _campo_eas(eas_field, xi1, xi2)

    eps0, eps1, eps2 = _deformacoes_lineares_totais(shell, u, xi1, xi2)
    l1 = (
        np.einsum("ijxy,jxy->ixy", c1, eps0, optimize=True)
        + np.einsum("ijxy,jxy->ixy", c2, eps1, optimize=True)
        + np.einsum("ijxy,jxy->ixy", c3, eps2, optimize=True)
    )
    rhs = np.einsum("nixy,ixy,xy->n", mu, l1[[2]], w_area, optimize=True)

    a = np.einsum(
        "ijxy,mixy,njxy,xy->mn",
        c2[2:3, 2:3],
        mu,
        mu,
        w_area,
        optimize=True,
    )
    return -np.linalg.solve(a, rhs)


def calcular_em_ponto(
    shell,
    u,
    xi1,
    xi2=0.0,
    *,
    n_z=6,
    eas_field=None,
    eas_alpha=None,
):
    """Retorna deslocamento global e resultantes fisicos na base local 1/2.

    As tensoes sao reconstruidas ponto a ponto na base ortonormal local da
    casca. Os resultantes seguem a definicao de secao usada pelo Abaqus:

        N_ij = integral(sigma_ij dxi3)
        M_ij = integral(xi3 sigma_ij dxi3)

    O determinante do shifter pertence ao momento generalizado conjugado da
    formulacao curvilinea, mas nao entra no momento fisico por unidade de
    largura reportado como SM pelo Abaqus.
    """
    xi1 = np.atleast_2d(float(xi1))
    xi2 = np.atleast_2d(float(xi2))
    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    if len(u) != n_dof:
        raise ValueError(f"U possui {len(u)} termos, mas o modelo possui {n_dof} DOFs")

    eps0_total, eps1_total, eps2_total = _deformacoes_lineares_totais(
        shell, u, xi1, xi2
    )

    if eas_field is not None and eas_alpha is not None:
        mu = np.stack(
            [eas_field.shape_function(i, xi1, xi2) for i in range(len(eas_alpha))]
        )
        eps1_total[2] += np.einsum("n,nxy->xy", eas_alpha, mu)

    h = shell.thickness(xi1, xi2)
    xi3, wz = gauss_weights_simple_integral((-h / 2, h / 2), n_z)
    det_shifter = shell.mid_surface_geometry.determinant_shifter_tensor(
        xi1, xi2, xi3
    )
    c_material = constitutive_matrix_in_material_frame(
        shell.mid_surface_geometry, shell.material, (xi1, xi2, xi3)
    )
    if c_material.ndim == 2:
        c_material = np.einsum("ij,xyz->ijxyz", c_material, xi3**0)

    kappa_1, kappa_2, kappa_12 = shear_correction_factor(
        c_material, xi3, wz, det_shifter
    )
    c_material[4, 4] = np.einsum(
        "xyz,xy->xyz", c_material[4, 4], kappa_1
    )
    c_material[3, 3] = np.einsum(
        "xyz,xy->xyz", c_material[3, 3], kappa_2
    )
    c_material[3, 4] = np.einsum(
        "xyz,xy->xyz", c_material[3, 4], kappa_12
    )
    c_material[4, 3] = np.einsum(
        "xyz,xy->xyz", c_material[4, 3], kappa_12
    )

    deformacao_curvilinea = (
        eps0_total[..., np.newaxis]
        + eps1_total[..., np.newaxis] * xi3
        + eps2_total[..., np.newaxis] * xi3**2
    )
    transformacao = transformation_matrix(
        shell.mid_surface_geometry, (xi1, xi2, xi3)
    )
    deformacao_local = np.einsum(
        "ijxyz,jxyz->ixyz",
        transformacao,
        deformacao_curvilinea,
        optimize=True,
    )
    tensao_local = np.einsum(
        "ijxyz,jxyz->ixyz",
        c_material,
        deformacao_local,
        optimize=True,
    )
    n_fisico = np.einsum(
        "ixyz,xyz->ixy", tensao_local, wz, optimize=True
    )
    m_fisico = np.einsum(
        "ixyz,xyz->ixy", tensao_local, xi3 * wz, optimize=True
    )

    reciprocal = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)
    u_local = shell.displacement_expansion(u, xi1, xi2)
    u_global = sum(u_local[i] * reciprocal[i] for i in range(3))

    n_fisico = np.squeeze(n_fisico)
    m_fisico = np.squeeze(m_fisico)

    return {
        "U_global_m": np.squeeze(u_global).astype(float),
        "N11_N_per_m": float(n_fisico[0]),
        "N22_N_per_m": float(n_fisico[1]),
        "N12_N_per_m": float(n_fisico[5]),
        "M11_N": float(m_fisico[0]),
        "M22_N": float(m_fisico[1]),
        "M12_N": float(m_fisico[5]),
        "Q13_N_per_m": float(n_fisico[4]),
        "Q23_N_per_m": float(n_fisico[3]),
    }

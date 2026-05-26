import numpy as np
import os
from examples.fidelity_model.criar_casca_parabolica import criar_casca_parabolica
from shellpy.fsdt6.constitutive_matrix_in_shell_frame import constitutive_matrix_in_shell_frame
from shellpy.fsdt6.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame
from shellpy.fsdt6.shear_correction_factor import shear_correction_factor
from shellpy.fsdt6.strain_vector import linear_strain_vector
from shellpy.numeric_integration.gauss_integral import gauss_weights_simple_integral


def calcular_esforcos_e_deslocamento(shell, U_result, xi1=1e-6, xi2=0.0):
    """
    Avalia o deslocamento e os esforços internos em um ponto específico (xi1, xi2).
    """
    xi1 = np.atleast_2d(xi1)
    xi2 = np.atleast_2d(xi2)
    n_z = 6
    h = shell.thickness(xi1, xi2)
    xi3, Wz = gauss_weights_simple_integral((-h / 2, h / 2), n_z)

    # CORREÇÃO 1: Inicializar as deformações totais com zero.
    # Assumindo que linear_strain_vector retorna vetores de tamanho 6 (Voigt)
    eps0T = np.zeros((6, 1, 1))
    eps1T = np.zeros((6, 1, 1))
    eps2T = np.zeros((6, 1, 1))

    ndof = shell.displacement_expansion.number_of_degrees_of_freedom()
    for i in range(ndof):
        eps0, eps1, eps2 = linear_strain_vector(shell.mid_surface_geometry, shell.displacement_expansion, i, xi1, xi2)
        eps0T += eps0 * U_result[i]
        eps1T += eps1 * U_result[i]
        eps2T += eps2 * U_result[i]

    # ... [O restante do seu código de det_shifter_tensor e kappa se mantém] ...
    det_shifter_tensor = shell.mid_surface_geometry.determinant_shifter_tensor(xi1, xi2, xi3)
    C_material = constitutive_matrix_in_material_frame(shell.mid_surface_geometry, shell.material, (xi1, xi2, xi3))

    if C_material.ndim == 2:
        # Se for 2D, expandimos para a 3ª dimensão (z)
        C_material = np.einsum('ij, z->ijz', C_material, xi3 ** 0)

    kappa_x, kappa_y, kappa_xy = shear_correction_factor(C_material, xi3, Wz, det_shifter_tensor)

    print('kappa_x = ', kappa_x.mean())
    print('kappa_y = ', kappa_y.mean())
    print('kappa_xy = ', kappa_xy.mean())

    C_material[4, 4] = C_material[4, 4] * kappa_x
    C_material[3, 3] = C_material[3, 3] * kappa_y
    C_material[3, 4] = C_material[3, 4] * kappa_xy
    C_material[4, 3] = C_material[4, 3] * kappa_xy

    C = constitutive_matrix_in_shell_frame(shell.mid_surface_geometry, C_material, (xi1, xi2, xi3))

    # CORREÇÃO 4: Como estamos num ponto, não temos as dimensões x,y no einsum, apenas z.
    C0 = np.einsum('ijxyz, xyz->ijxy', C, (xi3 ** 0) * det_shifter_tensor * Wz)
    C1 = np.einsum('ijxyz, xyz->ijxy', C, (xi3 ** 1) * det_shifter_tensor * Wz)
    C2 = np.einsum('ijxyz, xyz->ijxy', C, (xi3 ** 2) * det_shifter_tensor * Wz)
    C3 = np.einsum('ijxyz, xyz->ijxy', C, (xi3 ** 3) * det_shifter_tensor * Wz)
    C4 = np.einsum('ijxyz, xyz->ijxy', C, (xi3 ** 4) * det_shifter_tensor * Wz)

    # CORREÇÃO 2: Utilizar as deformações TOTAIS (eps_T) em vez das iterativas (eps)
    L0_lin = (np.einsum('ijxy, jxy->ixy', C0, eps0T, optimize=True) +
              np.einsum('ijxy, jxy->ixy', C1, eps1T, optimize=True) +
              np.einsum('ijxy, jxy->ixy', C2, eps2T, optimize=True))

    L1_lin = (np.einsum('ijxy, jxy->ixy', C1, eps0T, optimize=True) +
              np.einsum('ijxy, jxy->ixy', C2, eps1T, optimize=True) +
              np.einsum('ijxy, jxy->ixy', C3, eps2T, optimize=True))


    M1, M2, M3 = shell.mid_surface_geometry.natural_base(xi1, xi2)
    N1, N2, N3 = shell.mid_surface_geometry.reciprocal_base(xi1, xi2)

    u_avaliado = shell.displacement_expansion(U_result, xi1, xi2)
    desloc = u_avaliado[0] * N1 + u_avaliado[1] * N2 + u_avaliado[2] * N3

    L0_lin=np.squeeze(L0_lin)
    L1_lin = np.squeeze(L1_lin)
    desloc = np.squeeze(desloc)

    desloc_z = desloc[2]

    # CORREÇÃO 3: Montagem do vetor de esforços para retorno.
    # L0_lin contém [N11, N22, N33, Q23, Q13, N12] (dependendo da sua ordem de Voigt)
    # L1_lin contém [M11, M22, M33, ...]

    # IMPORTANTE: Como o seu vetor de deformações está na ordem de Voigt clássica
    # (onde o 3º elemento é epsilon_33), verifique os índices exatos de N12, Q13 e Q23
    # para montar a lista compatível com o cabeçalho do seu TXT.

    # Exemplo de montagem hipotética (Ajuste os índices conforme seu tensor constitutivo):
    # N11 = L0_lin[0], N22 = L0_lin[1], N12 = L0_lin[5]
    # M11 = L1_lin[0], M22 = L1_lin[1], M12 = L1_lin[5]
    # Q13 = L0_lin[4], Q23 = L0_lin[3]

    esforcos = np.array([
        L0_lin[0],  # N11
        L0_lin[1],  # N22
        L0_lin[5],  # N12 (ajuste o índice se necessário)
        L1_lin[0],  # M11
        L1_lin[1],  # M22
        L1_lin[5],  # M12 (ajuste o índice se necessário)
        L0_lin[4],  # Q13 (ajuste o índice se necessário)
        L0_lin[3]  # Q23 (ajuste o índice se necessário)
    ])

    return desloc_z, esforcos


def extrair_resultados_para_txt(arquivo_entrada, diretorio_u, fidelidade="HF",
                                arquivo_saida="resultados_extraidos.txt"):
    """
    Lê os parâmetros do projeto, carrega os vetores U salvos e salva um arquivo .txt
    com o deslocamento e esforços no centro da casca.
    """
    print(f"Iniciando extração de dados. Lendo parâmetros de: {arquivo_entrada}")
    dados = np.loadtxt(arquivo_entrada, delimiter=',')
    if dados.ndim == 1:
        dados = dados.reshape(1, -1)

    total_casos = dados.shape[0]
    matriz_resultados = []

    # Coordenadas do centro da casca
    xi1_centro = 1e-6  # Próximo a zero para evitar singularidade
    xi2_centro = 0.0

    for i, linha in enumerate(dados):
        print(f"Processando resultados do caso {i + 1}/{total_casos}...")

        # 1. Remontar a casca para ter acesso à geometria e material
        params = {
            "L": linha[0], "H_L": linha[1], "e_L": linha[2],
            "Ei_GPa": linha[3], "Ee_Ei": linha[4], "nu": linha[5], "gamma": linha[6]
        }
        shell, _, _ = criar_casca_parabolica(params, fidelidade=fidelidade)

        # 2. Carregar o vetor de deslocamento U previamente salvo
        nome_arquivo_u = f"U_{fidelidade}_caso_{i:04d}.npy"
        caminho_completo = os.path.join(diretorio_u, nome_arquivo_u)

        try:
            U_result = np.load(caminho_completo)
        except FileNotFoundError:
            print(f"  [Erro] Arquivo {nome_arquivo_u} não encontrado. Pulando caso.")
            continue

        # 3. Calcular grandezas de interesse
        desloc_z, esforços = calcular_esforcos_e_deslocamento(shell, U_result, xi1_centro, xi2_centro)

        # 4. Concatenar a linha de resultado (Deslocamento Z, N11, N22, M11, etc.)
        linha_resultado = [desloc_z] + esforços.tolist()
        matriz_resultados.append(linha_resultado)

    # 5. Salvar a matriz final no arquivo txt
    # Adicionando um cabeçalho para organização
    header = "Uz_centro\tN11\tN22\tN12\tM11\tM22\tM12\tQ13\tQ23"
    np.savetxt(arquivo_saida, matriz_resultados, delimiter='\t', fmt='%1.6e', header=header, comments='')
    print(f"\nResultados gravados com sucesso em: {arquivo_saida}")


if __name__ == "__main__":
    # Exemplo de uso
    fidelidade = "LF"
    extrair_resultados_para_txt(
        arquivo_entrada=f"X_{fidelidade}.txt",
        diretorio_u=f"resultados_{fidelidade}",
        fidelidade=fidelidade,
        arquivo_saida=f"resultados_centro_{fidelidade}.txt"
    )
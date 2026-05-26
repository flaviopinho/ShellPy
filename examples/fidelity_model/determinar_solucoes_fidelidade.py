import numpy as np
import os

# Importações do core do seu projeto
from examples.fidelity_model.criar_casca_parabolica import criar_casca_parabolica
from shellpy.fsdt6 import load_energy
from shellpy.fsdt7_eas import stiffness_matrix


def resolver_e_salvar_cascas(arquivo_entrada, fidelidade="HF", diretorio_saida="resultados_u"):
    """
    Lê os parâmetros de projeto do arquivo especificado, resolve o sistema da casca
    e salva os vetores de deslocamento U em disco.
    """
    # Cria o diretório de saída caso não exista
    os.makedirs(diretorio_saida, exist_ok=True)

    print(f"Lendo dados do arquivo: {arquivo_entrada}")
    # Carrega os dados (separados por vírgula)
    dados = np.loadtxt(arquivo_entrada, delimiter=',')

    # Garante que dados seja um array 2D mesmo se houver apenas uma linha no arquivo
    if dados.ndim == 1:
        dados = dados.reshape(1, -1)

    total_casos = dados.shape[0]
    print(f"Total de casos a serem processados: {total_casos}\n")

    for i, linha in enumerate(dados):
        print(f"--- Processando caso {i + 1}/{total_casos} ({fidelidade}) ---")

        # 1. Montagem dos parâmetros mapeando as 7 colunas do arquivo
        params = {
            "L": linha[0],
            "H_L": linha[1],
            "e_L": linha[2],
            "Ei_GPa": linha[3],
            "Ee_Ei": linha[4],
            "nu": linha[5],
            "gamma": linha[6]
        }

        # 2. Criação da casca com a fidelidade definida
        shell, eas_field, (nx, ny, nz) = criar_casca_parabolica(params, fidelidade=fidelidade)

        # 3. Avaliação das Cargas e da Matriz de Rigidez
        U_ext = load_energy(shell, nx, ny)
        F_ext = -U_ext
        K = stiffness_matrix(shell, eas_field, nx, ny, nz)

        # 4. Resolução do Sistema Linear
        U_result = np.linalg.solve(K, F_ext)

        # 5. Salvar os resultados de deslocamento
        nome_arquivo_saida = f"U_{fidelidade}_caso_{i:04d}.npy"
        caminho_completo = os.path.join(diretorio_saida, nome_arquivo_saida)

        np.save(caminho_completo, U_result)
        print(f"Deslocamentos do caso {i + 1} salvos com sucesso em: {caminho_completo}\n")


if __name__ == "__main__":
    # Exemplo de uso para alta fidelidade
    # resolver_e_salvar_cascas("X_HF.txt", fidelidade="HF", diretorio_saida="resultados_HF")

    # Exemplo de uso para baixa fidelidade
    resolver_e_salvar_cascas("X_HF.txt", fidelidade="HF", diretorio_saida="resultados_HF")

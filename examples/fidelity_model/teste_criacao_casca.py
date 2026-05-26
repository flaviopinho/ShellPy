import numpy as np

from examples.fidelity_model.criar_casca_parabolica import criar_casca_parabolica
from shellpy.fsdt6 import load_energy
from shellpy.fsdt7_eas import stiffness_matrix
# from shellpy.tensor_derivatives import tensor_derivative # Mantido caso precise da sua API
from shellpy.utils.plot_deformed_shell import plot_deformed_shell

if __name__ == "__main__":
    # 1. Inicialização do dicionário de parâmetros
    params = {}
    params["L"] = 10.0
    params["H_L"] = 0.2  # Razão Altura / Vão (Casca bem profunda)
    params["e_L"] = 0.01  # Razão Espessura / Vão
    params["Ei_GPa"] = 10.0  # Módulo do 1/3 central (informado em GPa, a função multiplica por 1e9)
    params["Ee_Ei"] = 2  # Razão de rigidez Ee/Ei (ex: borda 50% mais rígida)
    params["nu"] = 0.3  # Coeficiente de Poisson
    params["gamma"] = 2000.0 * 9.81  # Peso específico (N/m³)

    # Dica: Use "LF" para testar se o script roda rápido. Quando estiver redondo, troque para "HF".
    shell, eas_field, (nx, ny, nz) = criar_casca_parabolica(params, fidelidade="HF")

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    print(f"Modelo montado. Graus de liberdade (DOF): {n_dof}")

    # ------------------------------------------------------------------
    # 2. Obtenção do Vetor de Forças Externas e Matriz de Rigidez
    # ------------------------------------------------------------------
    print("Calculando vetor de forças e matriz de rigidez...")

    # O Funcional de Energia Típico é Pi = U_int - U_ext (onde U_ext = F_ext^T * U).
    # Dependendo da implementação da sua load_energy, ela já devolve o vetor avaliado.
    U_ext = np.array(load_energy(shell))

    # Se load_energy devolveu os termos de energia, o vetor de força é o seu gradiente negativo (ou direto, dependendo do sinal que você usou).
    F_ext = -U_ext

    # Alternativa usando sua API original caso o U_ext seja um objeto simbólico/tensor:
    # F_ext = tensor_derivative(U_ext, 0)

    K = stiffness_matrix(shell, eas_field, nx, ny, nz)

    # ------------------------------------------------------------------
    # 3. Resolução do Sistema Linear [K]{U} = {F}
    # ------------------------------------------------------------------
    print("Resolvendo o sistema linear [K]{U} = {F}...")

    # np.linalg.solve é muito mais eficiente e numericamente estável que inverter a matriz
    U_result = np.linalg.solve(K, F_ext)

    # ------------------------------------------------------------------
    # 4. Chamada da Função de Plot
    # ------------------------------------------------------------------
    print("Gerando o plot 3D com PyVista...")

    # Reconstroi o valor real da espessura 'e' (m) para escalar a deformação visual
    e = params["e_L"] * params["L"]

    plot_deformed_shell(
        shell=shell,
        U=U_result,
        file_name="resultado_casca_peso_proprio.png",
        n_1=40,  # Pontos na direção radial
        n_2=60,  # Pontos na direção circunferencial
        n_3=3,  # Pontos na espessura
        max_deformation=0.1 * e,  # Escala a deformação máxima para 10% da espessura
        window_size=(1024, 768)
    )

    print(shell.displacement_expansion(U_result, 0, 0)[2])

    print("Plot salvo com sucesso: resultado_casca_peso_proprio.png")
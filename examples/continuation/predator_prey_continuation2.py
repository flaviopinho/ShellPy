import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

from shellpy.continuationpy import Continuation2


def predator_pray_residue(u, *args):
    n = 2
    o = 3

    x = u[:n]
    p = u[n:n + o]

    F = np.array([p[0] * x[0] * (1 - x[0]) - x[0] * x[1] - p[2] * (1 - np.exp(-p[1] * x[0])),
                  -x[1] + p[0] * x[0] * x[1]])

    g = np.array([p[0] - 3, p[1] - 5])

    H = np.concatenate((F, g))

    return H


def predator_pray_jacobian(u, *args):
    n = 2
    o = 3

    x = u[:n]
    p = u[n:n + o]

    dFdx = np.array([[p[0] * (1 - x[0]) - p[0] * x[0] - x[1] - p[2] * p[1] * np.exp(-p[1] * x[0]), -x[0]],
                     [p[0] * x[1], p[0] * x[0] - 1]])
    dFdp = np.array([[x[0] * (1 - x[0]), -p[2] * x[0] * np.exp(-p[1] * x[0]), -(1 - np.exp(-p[1] * x[0]))],
                     [x[0] * x[1], 0, 0]])

    dgdx = np.zeros((n, n))
    dgdp = np.array([[1, 0, 0],
                     [0, 1, 0]])

    J = np.block([[dFdx, dFdp], [dgdx, dgdp]])

    return J


def stability_fixed_point(u, J, model, *args):
    # Extrai a submatriz Jx
    Jx = J[:model['n'], :model['n']]

    # Determinação dos autovalores de Jx
    eigen_values = np.linalg.eigvals(Jx)

    # Partes reais e imaginárias dos autovalores
    real_part = np.real(eigen_values)
    imaginary_part = np.imag(eigen_values)

    # Estabilidade: maior parte real
    stability = np.max(real_part)

    tipo = None
    if 'tipo' in locals():  # Para verificar se a variável tipo foi definida
        # Análise do tipo de bifurcação
        index_real_positivo = real_part > 0
        index_real_negativo = real_part < 0
        num_real_positivo = np.sum(index_real_positivo)
        num_real_negativo = np.sum(index_real_negativo)

        if num_real_positivo == 2 and np.any(imaginary_part[index_real_positivo] != 0):
            tipo = 'H'  # Hopf
        elif num_real_positivo == 1 and num_real_negativo >= 0:
            tipo = 'SN'  # Ponto de sela
        elif num_real_positivo == 0 and num_real_negativo >= 0:
            tipo = 'PR'  # Ponto regular
        else:
            tipo = 'BC'  # Bifurcação complexa

    return stability, tipo


if __name__ == "__main__":
    # Numero de variaveis
    n = 2
    # Numero de parametros
    p = 3

    # Limites de interesse das variaveis e parametros
    boundary = np.array([[-1, 2],
                         [-1, 3],
                         [2.9, 3.1],
                         [4.9, 5.1],
                         [0, 1]])

    # Definindo modelo
    modelo = {'n': n,
              'p': p,
              'residue': predator_pray_residue,
              'jacobian': predator_pray_jacobian,
              'stability_check': stability_fixed_point,
              'boundary': boundary}

    # Utilizando a Continuation2
    continuation = Continuation2(modelo)

    # ATENÇÃO: Configurações obrigatórias para o Continuation2 replicar o Continuation1
    continuation.parameters['plot_real_time'] = True
    continuation.parameters['determine_bifurcation'] = True
    continuation.parameters['determine_branch_point'] = True

    # Determinacao de um ponto regular inicial
    u0 = np.array([1 / 3, 2, 3, 5, 0])
    H0 = continuation.model['residue'](u0, continuation.model)
    J0 = continuation.model['jacobian'](u0, continuation.model)
    t0 = continuation.tangent_vector(J0)
    w0 = 1

    print("Iniciando Branch 1...")
    continuation.continue_branch(u0, t0, w0, 'Branch1')

    # Busca pelo primeiro ponto de ramificação (BPS)
    u = None
    tu = None
    for point_data in continuation.branches['Branch1']:
        if point_data["point_type"] == "BPS":
            u = point_data['u']
            tu = point_data['t_u']
            break

    if u is not None:
        # Como o Continuation2 não possui o método branch_switching embutido,
        # calculamos o espaço nulo da Jacobiana diretamente (exatamente como o Continuation1 fazia)
        J = continuation.model['jacobian'](u, continuation.model)
        M = scipy.linalg.null_space(J, rcond=continuation.parameters['tol_rank'])

        if M.shape[1] >= 2:
            t1, t2 = M[:, 0], M[:, 1]

            print(np.dot(t1, tu), np.dot(t2, tu))
            if abs(np.dot(t1, tu)) < abs(np.dot(t2, tu)):
                tb = t1
            else:
                tb = t2

            print("Iniciando Branch 2 e 3...")
            continuation.continue_branch(u, t1, -w0, 'Branch2')
            continuation.continue_branch(u, t1, w0, 'Branch3')

            # Busca por BPS no Branch3
            u_b3 = None
            tu_b3 = None
            if 'Branch3' in continuation.branches:
                for point_data in continuation.branches['Branch3']:
                    if point_data["point_type"] == "BPS":
                        u_b3 = point_data['u']
                        tu_b3 = point_data['t_u']
                        break

            if u_b3 is not None:
                J_b3 = continuation.model['jacobian'](u_b3, continuation.model)
                M_b3 = scipy.linalg.null_space(J_b3, rcond=continuation.parameters['tol_rank'])

                if M_b3.shape[1] >= 2:
                    t1_b3, t2_b3 = M_b3[:, 0], M_b3[:, 1]

                    print(np.dot(t1_b3, tu_b3), np.dot(t2_b3, tu_b3))
                    if abs(np.dot(t1_b3, tu_b3)) < abs(np.dot(t2_b3, tu_b3)):
                        tb_b3 = t1_b3
                    else:
                        tb_b3 = t2_b3

                    print("Iniciando Branch 4 e 5...")
                    continuation.continue_branch(u_b3, t1_b3, w0, 'Branch4')
                    continuation.continue_branch(u_b3, -t1_b3, w0, 'Branch5')

    # Mantém o gráfico aberto no final da execução
    plt.ioff()
    plt.show()
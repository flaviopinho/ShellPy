import numpy as np


def generate_abaqus_inp(filename="casca_modelo.inp"):
    # =========================================================================
    # 1. PARÂMETROS DO MATERIAL E GEOMETRIA
    # =========================================================================
    E_1, nu_1, rho1 = 20e9, 0.30, 2000.0
    E_2, nu_2, rho2 = 10e9, 0.30, 2000.0

    L = 10.0
    H = 2.0
    t = 0.1

    n_1 = 20
    n_2 = 50

    r_min = 1e-2
    r_max = L / 2.0

    # =========================================================================
    # 2. MALHA NO ESPAÇO PARAMÉTRICO (xi1, xi2, zeta)
    # =========================================================================
    xi1_vals = np.linspace(r_min, r_max, 2 * n_1 + 1)
    xi2_vals = np.linspace(0, 2 * np.pi, 2 * n_2, endpoint=False)
    zeta_vals = np.linspace(-t / 2.0, t / 2.0, 13)

    used_ijk = set()
    elements = []
    elem_id = 1

    # =========================================================================
    # 3. CONECTIVIDADE E ATRIBUIÇÃO DE MATERIAIS
    # =========================================================================
    for e3 in range(6):
        for e1 in range(n_1):
            for e2 in range(n_2):
                i_base, j_base, k_base = 2 * e1, 2 * e2, 2 * e3

                ijk_list = [
                    (i_base, j_base, k_base), (i_base + 2, j_base, k_base),
                    (i_base + 2, j_base + 2, k_base), (i_base, j_base + 2, k_base),
                    (i_base, j_base, k_base + 2), (i_base + 2, j_base, k_base + 2),
                    (i_base + 2, j_base + 2, k_base + 2), (i_base, j_base + 2, k_base + 2),
                    (i_base + 1, j_base, k_base), (i_base + 2, j_base + 1, k_base),
                    (i_base + 1, j_base + 2, k_base), (i_base, j_base + 1, k_base),
                    (i_base + 1, j_base, k_base + 2), (i_base + 2, j_base + 1, k_base + 2),
                    (i_base + 1, j_base + 2, k_base + 2), (i_base, j_base + 1, k_base + 2),
                    (i_base, j_base, k_base + 1), (i_base + 2, j_base, k_base + 1),
                    (i_base + 2, j_base + 2, k_base + 1), (i_base, j_base + 2, k_base + 1)
                ]

                ijk_wrapped = [(i, j % (2 * n_2), k) for (i, j, k) in ijk_list]
                used_ijk.update(ijk_wrapped)

                if e3 in [0, 1, 4, 5]:
                    mat_id = 1
                else:
                    mat_id = 2

                elements.append({'id': elem_id, 'nodes': ijk_wrapped, 'mat': mat_id})
                elem_id += 1

    # =========================================================================
    # 4. MAPEAMENTO GEOMÉTRICO E CÁLCULO DOS NÓS 3D
    # =========================================================================
    node_coords = {}
    ijk_to_id = {}
    curr_node_id = 1

    for (i, j, k) in sorted(used_ijk):
        xi1, xi2, zeta = xi1_vals[i], xi2_vals[j], zeta_vals[k]

        Nx = 8 * H * (xi1 ** 2) * np.cos(xi2) / (L ** 2)
        Ny = 8 * H * (xi1 ** 2) * np.sin(xi2) / (L ** 2)
        Nz = xi1
        N_mag = np.sqrt(Nx ** 2 + Ny ** 2 + Nz ** 2)
        nx, ny, nz = Nx / N_mag, Ny / N_mag, Nz / N_mag

        Z_sym = H * (1 - 4 * (xi1 ** 2) / (L ** 2))
        X = xi1 * np.cos(xi2) + zeta * nx
        Y = xi1 * np.sin(xi2) + zeta * ny
        Z = Z_sym + zeta * nz

        ijk_to_id[(i, j, k)] = curr_node_id
        node_coords[curr_node_id] = (X, Y, Z)
        curr_node_id += 1

    # =========================================================================
    # 5. ESCRITA DO ARQUIVO INP (COM CORREÇÕES DE SINTAXE)
    # =========================================================================
    with open(filename, "w") as f:
        f.write("*HEADING\nCasca em elementos C3D20 gerada por script Python\n")

        f.write("*NODE, NSET=ALL_NODES\n")
        for nid in sorted(node_coords.keys()):
            X, Y, Z = node_coords[nid]
            f.write(f"{nid}, {X:12.6e}, {Y:12.6e}, {Z:12.6e}\n")

        f.write("*ELEMENT, TYPE=C3D20, ELSET=SET_MAT1\n")
        for el in elements:
            if el['mat'] == 1:
                nids = [ijk_to_id[ijk] for ijk in el['nodes']]
                s1 = ", ".join(map(str, nids[:15]))
                s2 = ", ".join(map(str, nids[15:]))
                # CORREÇÃO: Adicionada a vírgula após s1 para indicar continuação
                f.write(f"{el['id']}, {s1},\n{s2}\n")

        f.write("*ELEMENT, TYPE=C3D20, ELSET=SET_MAT2\n")
        for el in elements:
            if el['mat'] == 2:
                nids = [ijk_to_id[ijk] for ijk in el['nodes']]
                s1 = ", ".join(map(str, nids[:15]))
                s2 = ", ".join(map(str, nids[15:]))
                # CORREÇÃO: Adicionada a vírgula após s1 para indicar continuação
                f.write(f"{el['id']}, {s1},\n{s2}\n")

        f.write("*NSET, NSET=BOUNDARY_RMAX\n")
        bound_nodes = [ijk_to_id[ijk] for ijk in used_ijk if ijk[0] == 2 * n_1]
        for idx in range(0, len(bound_nodes), 16):
            chunk = bound_nodes[idx:idx + 16]
            line = ", ".join(map(str, chunk))
            # CORREÇÃO: Adicionada a vírgula se a lista for continuar na próxima linha
            if idx + 16 < len(bound_nodes):
                line += ","
            f.write(line + "\n")

        f.write("*MATERIAL, NAME=MAT1\n")
        f.write("*DENSITY\n")
        f.write(f"{rho1}\n")  # CORREÇÃO: Removida a vírgula final desnecessária
        f.write("*ELASTIC\n")
        f.write(f"{E_1}, {nu_1}\n")

        f.write("*MATERIAL, NAME=MAT2\n")
        f.write("*DENSITY\n")
        f.write(f"{rho2}\n")  # CORREÇÃO: Removida a vírgula final desnecessária
        f.write("*ELASTIC\n")
        f.write(f"{E_2}, {nu_2}\n")

        f.write("*SOLID SECTION, ELSET=SET_MAT1, MATERIAL=MAT1\n")
        f.write("*SOLID SECTION, ELSET=SET_MAT2, MATERIAL=MAT2\n")

        # Step com Condições de Contorno e Cargas
        f.write("*STEP\n")
        f.write("*STATIC\n")

        f.write("*BOUNDARY\n")
        f.write("** Fixando a borda externa (r_max)\n")
        f.write("BOUNDARY_RMAX, 1, 3, 0.0\n")

        # INCLUSÃO DO PESO PRÓPRIO
        f.write("** Carga de gravidade (Aceleração de 9.81 m/s² em -Z)\n")
        f.write("*DLOAD\n")
        # Sintaxe: ELSET, GRAV, magnitude, dir_X, dir_Y, dir_Z
        f.write("SET_MAT1, GRAV, 9.81, 0.0, 0.0, -1.0\n")
        f.write("SET_MAT2, GRAV, 9.81, 0.0, 0.0, -1.0\n")

        f.write("*END STEP\n")

    print(f"Arquivo '{filename}' gerado e formatado para importadores estritos.")


if __name__ == "__main__":
    generate_abaqus_inp()
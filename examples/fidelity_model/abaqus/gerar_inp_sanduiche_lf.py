"""Gera casos HF ou LF do CSV para validacao no Abaqus com elementos S8R.

O arquivo usa uma malha completa de 360 graus. No HF, a secao possui tres
laminas Ee/Ei/Ee; no LF, a secao e homogenea com E=Ei. Os resultantes ``SF``
do Abaqus incluem os momentos de secao SM1, SM2 e SM3.

Convencoes do modelo:

* X7 e a massa especifica ``rho`` em kg/m3;
* a gravidade vale 10 m/s2 por padrao;
* unidades consistentes: m, kg, s, Pa e N;
* a borda externa recebe U1=U2=U3=UR1=UR2=UR3=0.
"""

from argparse import ArgumentParser
import csv
from math import cos, pi, sin, sqrt
from pathlib import Path


COLUNAS = {
    "X1": "L",
    "X2": "H_L",
    "X3": "e_L",
    "X4": "Ei_GPa",
    "X5": "Ee_Ei",
    "X6": "nu",
    "X7": "rho",
}


def ler_parametros_csv(caminho_csv, sample_id=1):
    """Le uma linha do CSV do Evangelista e converte X1...X7."""
    caminho_csv = Path(caminho_csv)
    with caminho_csv.open(newline="", encoding="utf-8-sig") as arquivo:
        leitor = csv.DictReader(arquivo)
        if leitor.fieldnames is None:
            raise ValueError("O CSV nao possui cabecalho")

        leitor.fieldnames = [nome.strip() for nome in leitor.fieldnames]
        faltantes = [nome for nome in ("SampleID", *COLUNAS) if nome not in leitor.fieldnames]
        if faltantes:
            raise ValueError("Colunas ausentes no CSV: %s" % ", ".join(faltantes))

        for linha in leitor:
            if int(float(linha["SampleID"])) != sample_id:
                continue

            parametros = {
                nome_fisico: float(linha[coluna])
                for coluna, nome_fisico in COLUNAS.items()
            }
            parametros["SampleID"] = sample_id
            parametros["Y1_referencia"] = float(linha["Y1"]) if linha.get("Y1") else None
            return parametros

    raise ValueError("SampleID=%d nao encontrado em %s" % (sample_id, caminho_csv))


def _formatar(valor):
    return "%.12g" % valor


def _escrever_lista(linhas, valores, por_linha=16):
    for inicio in range(0, len(valores), por_linha):
        linhas.append(", ".join(str(v) for v in valores[inicio:inicio + por_linha]))


def gerar_inp(
    caminho,
    parametros,
    fidelidade="HF",
    elementos_radiais=24,
    elementos_circunferenciais=72,
    r_min=0.01,
    gravidade=10.0,
):
    """Escreve o modelo S8R de 360 graus e retorna um resumo."""
    fidelidade = fidelidade.upper()
    if fidelidade not in {"HF", "LF"}:
        raise ValueError("fidelidade deve ser HF ou LF")
    if elementos_radiais < 3:
        raise ValueError("Sao necessarios pelo menos tres elementos radiais")
    if elementos_circunferenciais < 8:
        raise ValueError("Sao necessarios pelo menos oito elementos circunferenciais")

    if r_min <= 0.0:
        raise ValueError("r_min deve ser positivo para evitar o polo degenerado")

    p = parametros
    L = p["L"]
    H = p["H_L"] * L
    espessura = p["e_L"] * L
    Ei = p["Ei_GPa"] * 1.0e9
    Ee = p["Ee_Ei"] * Ei
    nu = p["nu"]
    densidade = p["rho"]
    r_max = L / 2.0
    if r_min >= r_max:
        raise ValueError("r_min deve ser menor que L/2")
    nr = elementos_radiais
    nt = elementos_circunferenciais
    ntheta_nos = 2 * nt

    def rotulo_no(i, j):
        return i * ntheta_nos + (j % ntheta_nos) + 1

    linhas = [
        "*HEADING",
        "Validacao %s caso %s - paraboloide" % (fidelidade, p["SampleID"]),
        "** Unidades: m, kg, s, Pa, N",
        (
                "** X = [L=%s m, H/L=%s, e/L=%s, Ei=%s GPa, "
                "Ee/Ei=%s, nu=%s, rho=%s kg/m3, g=%s m/s2]"
                % (
                    _formatar(L),
                    _formatar(p["H_L"]),
                    _formatar(p["e_L"]),
                    _formatar(p["Ei_GPa"]),
                    _formatar(p["Ee_Ei"]),
                    _formatar(nu),
                    _formatar(densidade),
                    _formatar(gravidade),
                )
        ),
        "** Direcao local 1: meridional; direcao local 2: circunferencial",
        "*PREPRINT, ECHO=NO, MODEL=NO, HISTORY=NO, CONTACT=NO",
        "*PART, NAME=SHELL",
        "*NODE",
    ]

    for i in range(2 * nr + 1):
        r = r_min + (r_max - r_min) * i / (2.0 * nr)
        z = H * (1.0 - 4.0 * r * r / (L * L))
        for j in range(ntheta_nos):
            # O no central de cada celula quadratica (i e j impares) nao
            # pertence ao elemento serendipito S8R.
            if i % 2 == 1 and j % 2 == 1:
                continue
            theta = 2.0 * pi * j / ntheta_nos
            linhas.append("%d, %s, %s, %s" % (
                rotulo_no(i, j),
                _formatar(r * cos(theta)),
                _formatar(r * sin(theta)),
                _formatar(z),
            ))

    linhas.append("*ELEMENT, TYPE=S8R, ELSET=EALL")
    centros = {}
    for ir in range(nr):
        for it in range(nt):
            i = 2 * ir
            j = 2 * it
            rotulo = ir * nt + it + 1
            conectividade = (
                rotulo_no(i, j), rotulo_no(i + 2, j),
                rotulo_no(i + 2, j + 2), rotulo_no(i, j + 2),
                rotulo_no(i + 1, j), rotulo_no(i + 2, j + 1),
                rotulo_no(i + 1, j + 2), rotulo_no(i, j + 1),
            )
            linhas.append("%d, %s" % (
                rotulo, ", ".join(str(no) for no in conectividade)
            ))
            centros[rotulo] = (
                r_min + (r_max - r_min) * (ir + 0.5) / nr,
                2.0 * pi * (it + 0.5) / nt,
            )

    # Uma orientacao por elemento evita ambiguidades no sistema local de uma
    # superficie curva: e1 segue o meridiano e e2 segue o paralelo.
    for rotulo, (r, theta) in centros.items():
        dz_dr = -8.0 * H * r / (L * L)
        norma = sqrt(1.0 + dz_dr * dz_dr)
        e1 = (cos(theta) / norma, sin(theta) / norma, dz_dr / norma)
        e2 = (-sin(theta), cos(theta), 0.0)
        linhas.extend([
            "*ELSET, ELSET=ELEMENT_%d" % rotulo,
            str(rotulo),
            "*ORIENTATION, NAME=ORI_%d, DEFINITION=COORDINATES" % rotulo,
            ", ".join(_formatar(v) for v in e1 + e2),
        ])
        if fidelidade == "HF":
            linhas.extend([
                ("*SHELL SECTION, ELSET=ELEMENT_%d, COMPOSITE, "
                 "ORIENTATION=ORI_%d" % (rotulo, rotulo)),
                "%s, 5, FACE, 0." % _formatar(espessura / 3.0),
                "%s, 5, CORE, 0." % _formatar(espessura / 3.0),
                "%s, 5, FACE, 0." % _formatar(espessura / 3.0),
            ])
        else:
            linhas.extend([
                ("*SHELL SECTION, ELSET=ELEMENT_%d, MATERIAL=CORE, "
                 "ORIENTATION=ORI_%d" % (rotulo, rotulo)),
                "%s, 5" % _formatar(espessura),
            ])

    for k in range(1, 4):
        ir = nr - k
        rotulos = [ir * nt + it + 1 for it in range(nt)]
        linhas.append("*ELSET, ELSET=BASE_RING_%d" % k)
        _escrever_lista(linhas, rotulos)
    tres_aneis = [
        ir * nt + it + 1
        for ir in range(nr - 3, nr)
        for it in range(nt)
    ]
    linhas.append("*ELSET, ELSET=BASE_3_RINGS")
    _escrever_lista(linhas, tres_aneis)

    for k in range(1, 4):
        ir = k - 1
        rotulos = [ir * nt + it + 1 for it in range(nt)]
        linhas.append("*ELSET, ELSET=CENTER_RING_%d" % k)
        _escrever_lista(linhas, rotulos)

    nos_base = [rotulo_no(2 * nr, j) for j in range(ntheta_nos)]
    linhas.append("*NSET, NSET=BOUNDARY_RMAX")
    _escrever_lista(linhas, nos_base)

    nos_centro = [rotulo_no(0, j) for j in range(ntheta_nos)]
    linhas.append("*NSET, NSET=CENTER_RMIN")
    _escrever_lista(linhas, nos_centro)
    linhas.extend([
        "*END PART",
        "*MATERIAL, NAME=FACE",
        "*DENSITY",
        _formatar(densidade),
        "*ELASTIC",
        "%s, %s" % (_formatar(Ee), _formatar(nu)),
        "*MATERIAL, NAME=CORE",
        "*DENSITY",
        _formatar(densidade),
        "*ELASTIC",
        "%s, %s" % (_formatar(Ei), _formatar(nu)),
        "*ASSEMBLY, NAME=ASSEMBLY",
        "*INSTANCE, NAME=SHELL-1, PART=SHELL",
        "*END INSTANCE",
        "*END ASSEMBLY",
        "*STEP, NAME=GRAVITY, NLGEOM=NO",
        "*STATIC",
        "0.1, 1.0, 1.0e-08, 0.1",
        "*BOUNDARY",
        "SHELL-1.BOUNDARY_RMAX, 1, 6, 0.0",
        "*DLOAD",
        "SHELL-1.EALL, GRAV, %s, 0.0, 0.0, -1.0" % _formatar(gravidade),
        "*OUTPUT, FIELD, FREQUENCY=1",
        "*NODE OUTPUT",
        "U, RF",
        # Salva resultantes em toda a casca para que o modelo completo possa
        # ser exibido no modulo Visualization. Os sets BASE_RING continuam
        # sendo usados pelo extrator para a comparacao quantitativa.
        "*ELEMENT OUTPUT, POSITION=CENTROIDAL, DIRECTIONS=YES",
        "SF",
        "*END STEP",
    ])

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text("\n".join(linhas) + "\n", encoding="ascii")
    return {
        "arquivo": str(caminho),
        "nos": (2 * nr + 1) * ntheta_nos - nr * nt,
        "elementos": nr * nt,
        "sample_id": p["SampleID"],
        "fidelidade": fidelidade,
        "rho_kg_m3": densidade,
        "gravidade_m_s2": gravidade,
        "gamma_N_m3": densidade * gravidade,
        "r_min_m": r_min,
        "r_base_elemento_m": r_min + (r_max - r_min) * (nr - 0.5) / nr,
    }


def main():
    parser = ArgumentParser()
    pasta_fidelidade = Path(__file__).resolve().parent.parent
    parser.add_argument("--fidelidade", choices=("HF", "LF"), default="HF")
    parser.add_argument(
        "--csv", type=Path,
    )
    parser.add_argument("--sample-id", type=int, default=1)
    parser.add_argument(
        "--output", type=Path,
    )
    parser.add_argument("--nr", type=int, default=48)
    parser.add_argument("--nt", type=int, default=72)
    parser.add_argument("--r-min", type=float, default=0.01)
    parser.add_argument("--gravidade", type=float, default=10.0)
    opcoes = parser.parse_args()
    if opcoes.csv is None:
        opcoes.csv = pasta_fidelidade / "dados" / "entradas_500.csv"
    if opcoes.output is None:
        opcoes.output = Path(__file__).parent / "inps" / (
            "sample_%d_%s_s8r.inp"
            % (opcoes.sample_id, opcoes.fidelidade.lower())
        )
    parametros = ler_parametros_csv(opcoes.csv, opcoes.sample_id)
    resumo = gerar_inp(
        opcoes.output,
        parametros,
        opcoes.fidelidade,
        opcoes.nr,
        opcoes.nt,
        opcoes.r_min,
        opcoes.gravidade,
    )
    print(resumo)


if __name__ == "__main__":
    main()

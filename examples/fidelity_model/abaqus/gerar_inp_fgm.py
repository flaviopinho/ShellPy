"""Gera um INP S8R para uma amostra do modelo HF-FGM.

Uso, da raiz ShellPy:
    python -m examples.fidelity_model.abaqus.gerar_inp_fgm --sample-id 273

O FGM contínuo do ShellPy é aproximado no Abaqus por 32 subcamadas
homogêneas. Cada subcamada recebe a média das propriedades em dois pontos de
Gauss. A ordem é SNEG para SPOS, acompanhando a normal da casca.
"""
from argparse import ArgumentParser
import csv
import math
import re
from pathlib import Path

try:
    from .gerar_inp_sanduiche_lf import gerar_inp
except ImportError:
    from gerar_inp_sanduiche_lf import gerar_inp


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "abaqus" / "inps"
N_SUBCAMADAS = 32
COLUNAS = {
    "X1": "L",
    "X2": "H_L",
    "X3": "e_L",
    "X4": "Ei_GPa",
    "X5": "Ee_Ei",
    "X6": "nu",
    "X7": "rho",
}


def ler_amostra(caminho_csv, sample_id):
    with Path(caminho_csv).open(newline="", encoding="utf-8-sig") as arquivo:
        for linha in csv.DictReader(arquivo):
            if int(linha["SampleID"]) == sample_id:
                faltantes = [nome for nome in (*COLUNAS, "X8") if nome not in linha]
                if faltantes:
                    raise ValueError("Colunas ausentes: " + ", ".join(faltantes))
                parametros = {fisico: float(linha[coluna]) for coluna, fisico in COLUNAS.items()}
                parametros["SampleID"] = sample_id
                parametros["X8"] = float(linha["X8"])
                return parametros
    raise ValueError(f"SampleID={sample_id} nao encontrado em {caminho_csv}")


def propriedades_fgm(s, ei, razao_e, rho_1, k):
    """Retorna E e rho na coordenada normalizada s em [0,1]."""
    v_2 = math.expm1(k * s) / math.expm1(k) if k else s
    e = ei * (1.0 + (razao_e - 1.0) * v_2)
    rho = rho_1 + (6000.0 - rho_1) * v_2
    return e, rho


def gerar_inp_fgm(caminho, parametros, nr=48, nt=72, r_min=0.01, gravidade=10.0):
    """Gera um deck HF-FGM e retorna o resumo da malha."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    resumo = gerar_inp(
        caminho, parametros, fidelidade="HF", elementos_radiais=nr,
        elementos_circunferenciais=nt, r_min=r_min, gravidade=gravidade,
    )
    deck = caminho.read_text(encoding="ascii")
    l, e_l, ei_gpa, razao_e, nu, rho_1, k = (
        parametros[nome] for nome in ("L", "e_L", "Ei_GPa", "Ee_Ei", "nu", "rho", "X8")
    )
    espessura = l * e_l
    ei = ei_gpa * 1.0e9
    plies, materiais = [], []
    for indice in range(N_SUBCAMADAS):
        pontos = [
            propriedades_fgm(
                (indice + 0.5 + deslocamento) / N_SUBCAMADAS,
                ei, razao_e, rho_1, k,
            )
            for deslocamento in (-0.5 / math.sqrt(3.0), 0.5 / math.sqrt(3.0))
        ]
        e, rho = (sum(valores) / 2.0 for valores in zip(*pontos))
        nome = f"FGM_{indice + 1:02d}"
        plies.append(f"{espessura / N_SUBCAMADAS:.14g}, 3, {nome}, 0.\n")
        materiais.append(
            f"*MATERIAL, NAME={nome}\n*DENSITY\n{rho:.14g}\n*ELASTIC\n{e:.14g}, {nu:.14g}\n"
        )

    deck, secoes_substituidas = re.subn(
        r"(?m)^(\*SHELL SECTION,[^\n]*COMPOSITE[^\n]*\n)"
        r"[^\n]*, FACE, 0\.\n[^\n]*, CORE, 0\.\n[^\n]*, FACE, 0\.\n",
        lambda correspondencia: correspondencia[1] + "".join(plies),
        deck,
    )
    if secoes_substituidas != resumo["elementos"]:
        raise ValueError("Numero de secoes FGM inconsistente com a malha")
    deck, materiais_substituidos = re.subn(
        r"(?ms)^\*MATERIAL, NAME=FACE\n.*?(?=^\*ASSEMBLY,)",
        "".join(materiais),
        deck,
    )
    if materiais_substituidos != 1:
        raise ValueError("Nao foi possivel substituir os materiais do sanduiche")
    deck = deck.replace(
        f"Validacao HF caso {parametros['SampleID']} - paraboloide",
        f"Validacao HF-FGM caso {parametros['SampleID']} - paraboloide\n"
        f"** X8={k:.16g}; {N_SUBCAMADAS} subcamadas de SNEG para SPOS\n"
        "** V2=expm1(X8*s)/expm1(X8), com V2=s para X8=0",
    )
    caminho.write_text(deck, encoding="ascii")
    resumo.update(
        fidelidade="HF-FGM",
        subcamadas=N_SUBCAMADAS,
        X8=k,
        rho_2_kg_m3=6000.0,
    )
    return resumo


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "dados" / "entradas_fgm_500.csv")
    parser.add_argument("--sample-id", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nr", type=int, default=48)
    parser.add_argument("--nt", type=int, default=72)
    parser.add_argument("--r-min", type=float, default=0.01)
    args = parser.parse_args()
    parametros = ler_amostra(args.csv, args.sample_id)
    destino = args.output or OUT / f"sample_{args.sample_id}_hf_fgm_s8r.inp"
    print(gerar_inp_fgm(destino, parametros, args.nr, args.nt, args.r_min))


if __name__ == "__main__":
    main()

"""Dados finais e decks Abaqus do exemplo de fidelidade."""
import csv
from pathlib import Path

import numpy as np

from examples.fidelity_model.abaqus.gerar_inp_fgm import gerar_inp_fgm, ler_amostra
from examples.fidelity_model.abaqus.gerar_inp_sanduiche_lf import gerar_inp, ler_parametros_csv


ROOT = Path(__file__).resolve().parents[1] / "examples" / "fidelity_model"
DATA = ROOT / "dados"


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_final_data_sets_are_complete_and_aligned():
    common = read_csv("entradas_500.csv")
    fgm = read_csv("entradas_fgm_500.csv")
    outputs = [
        read_csv("saidas_HF_sanduiche_500.csv"),
        read_csv("saidas_LF_5_modos_500.csv"),
        read_csv("saidas_HF_FGM_500.csv"),
    ]
    expected_ids = list(map(str, range(1, 501)))
    assert [row["SampleID"] for row in common] == expected_ids
    assert [row["SampleID"] for row in fgm] == expected_ids
    for common_row, fgm_row in zip(common, fgm):
        assert all(common_row[f"X{i}"] == fgm_row[f"X{i}"] for i in range(1, 8))
        assert -4.0 <= float(fgm_row["X8"]) <= 4.0
    for rows in outputs:
        assert [row["SampleID"] for row in rows] == expected_ids
        for row in rows:
            assert all(np.isfinite(float(row[name])) for name in ("Uz_centro_m", "M11_base_N", "M22_base_N"))


def test_hf_sandwich_metadata_explains_reused_results():
    rows = read_csv("saidas_HF_sanduiche_500.csv")
    reused = [row for row in rows if row["origem"] == "reaproveitado"]
    new = [row for row in rows if row["origem"] == "novo"]
    assert len(reused) == 287
    assert len(new) == 213
    assert all(not row["residuo_relativo"] for row in reused)
    assert all(row["residuo_status"] == "resultado_reaproveitado_sem_residuo_recalculado" for row in reused)
    assert all(float(row["residuo_relativo"]) < 1e-8 for row in new)


def test_abaqus_generators_create_sandwich_lf_and_fgm_decks(tmp_path):
    common = DATA / "entradas_500.csv"
    fgm = DATA / "entradas_fgm_500.csv"
    params = ler_parametros_csv(common, sample_id=273)
    hf_path = tmp_path / "hf.inp"
    lf_path = tmp_path / "lf.inp"
    gerar_inp(hf_path, params, fidelidade="HF", elementos_radiais=3, elementos_circunferenciais=8)
    gerar_inp(lf_path, params, fidelidade="LF", elementos_radiais=3, elementos_circunferenciais=8)
    assert hf_path.read_text(encoding="ascii").count("FACE, 0.") == 3 * 8 * 2
    assert "*MATERIAL, NAME=CORE" in lf_path.read_text(encoding="ascii")

    fgm_path = tmp_path / "fgm.inp"
    gerar_inp_fgm(fgm_path, ler_amostra(fgm, 273), nr=3, nt=8)
    deck = fgm_path.read_text(encoding="ascii")
    assert deck.count("*MATERIAL, NAME=FGM_") == 32
    assert deck.count("FGM_01, 0.") == 3 * 8
    assert "NAME=FACE" not in deck and "NAME=CORE" not in deck

# Cascas parabólicas de fidelidade variável

Este diretório reúne os resultados finais de 500 amostras de uma casca
parabólica de revolução engastada na borda externa, sob peso próprio com
gravidade de 10 m/s². As unidades são m, kg, s, Pa e N.

Cada amostra é definida por `SampleID` e pelos parâmetros abaixo.

| Parâmetro | Significado |
|---|---|
| `X1` | diâmetro da base `L` em m |
| `X2` | razão `H/L` |
| `X3` | razão `h/L` |
| `X4` | módulo `Ei` em GPa |
| `X5` | razão `Ee/Ei` |
| `X6` | coeficiente de Poisson |
| `X7` | massa específica da primeira fase em kg/m³ |
| `X8` | parâmetro de gradação do FGM, entre -4 e 4 |

## Dados finais

`dados/entradas_500.csv` contém os 500 valores comuns de `X1` a `X7`.
`dados/entradas_fgm_500.csv` contém os mesmos parâmetros com `X8` para o
modelo FGM.

As saídas registram `Uz_centro_m`, `M11_base_N`, `M22_base_N` e `M12_base_N`.
Os momentos são resultantes por unidade de comprimento, em N·m/m.

| Arquivo | Modelo |
|---|---|
| `saidas_HF_sanduiche_500.csv` | HF com três camadas `Ee/Ei/Ee` e 30 modos radiais |
| `saidas_LF_5_modos_500.csv` | LF homogêneo com `E=Ei` e 5 modos radiais |
| `saidas_HF_FGM_500.csv` | HF com gradação funcional e 30 modos radiais |

Todos os modelos usam um modo circunferencial, seis campos cinemáticos e
EAS. No FGM, `E` e `rho` variam de forma exponencial normalizada na espessura.
A face `z=-h/2` tem `Ei` e `X7`. A face `z=+h/2` tem `Ee=X5*Ei` e
`rho=6000 kg/m³`.

Os 500 valores do HF sanduíche estão disponíveis. A coluna `residuo_relativo`
foi recalculada para 213 casos. Os 287 resultados reaproveitados preservam os
valores originais e recebem o estado
`resultado_reaproveitado_sem_residuo_recalculado` em `residuo_status`.

## Modelos ShellPy

`modelos/criar_casca_sanduiche_lf.py` cria os modelos HF sanduíche e LF.
`modelos/criar_casca_fgm.py` cria o modelo HF-FGM e seu vetor de peso próprio
volumétrico. `modelos/pos_processamento_esforcos.py` calcula deslocamentos e
resultantes de seção.

## Abaqus

Os geradores escrevem uma malha S8R completa de 360 graus, com 48 elementos
radiais, 72 elementos circunferenciais, gravidade de 10 m/s² e engaste na
borda externa. As direções locais seguem o meridiano e a circunferência.

Na raiz `ShellPy`, os comandos abaixo geram decks para o caso 273.

```text
python -m examples.fidelity_model.abaqus.gerar_inp_sanduiche_lf --fidelidade HF --sample-id 273
python -m examples.fidelity_model.abaqus.gerar_inp_sanduiche_lf --fidelidade LF --sample-id 273
python -m examples.fidelity_model.abaqus.gerar_inp_fgm --sample-id 273
```

Os arquivos aparecem em `abaqus/inps/`. Para o FGM, a gradação contínua do
ShellPy é aproximada por 32 subcamadas homogêneas. Os resultados já comparados
com Abaqus estão em `abaqus/comparacao/`, com figuras PNG/PDF e tabelas CSV.
Os arquivos `.odb` não pertencem ao repositório.

## Histórico local

`legacy/` contém vetores de solução, ODBs, logs, checkpoints, scripts antigos
e fontes históricas. Ele permanece local e é ignorado pelo Git.

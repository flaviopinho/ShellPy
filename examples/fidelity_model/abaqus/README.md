# Validação no Abaqus

Esta pasta contém somente os arquivos necessários para montar uma validação
independente no Abaqus e os resultados gráficos já extraídos.

## Gerar os arquivos de entrada

Executar a partir da raiz do repositório:

```powershell
# Sanduíche: HF (30 modos) e LF (5 modos), para uma amostra do conjunto comum
python -m examples.fidelity_model.abaqus.gerar_inp_sanduiche_lf --sample-id 273 --fidelidade HF
python -m examples.fidelity_model.abaqus.gerar_inp_sanduiche_lf --sample-id 273 --fidelidade LF

# Material com gradação funcional: HF (30 modos)
python -m examples.fidelity_model.abaqus.gerar_inp_fgm --sample-id 273
```

Os arquivos são escritos em `inps/`. Três exemplos prontos da amostra 273
permanecem nesta pasta: HF-sanduíche, LF-sanduíche e HF-FGM.

## Rodar e comparar

Abrir o `.inp` no Abaqus/CAE ou executar o *job* no Abaqus. O carregamento é
gravidade com `g = 10 m/s²`; a malha de validação usa cascas S8R, com 48 anéis
radiais e 72 divisões angulares. Solicitar `U` e `SM` no último *frame* do
passo `GRAVITY`.

Para a comparação usar:

- `U3` nodal para o deslocamento vertical `U_z`;
- `SM2` no centróide do elemento do anel mais externo para o momento
  circunferencial de borda `M22`.

Os resultados do Abaqus devem ser exportados e confrontados com os CSVs em
`../dados/`. A pasta `comparacao/` contém as figuras e tabelas das validações
já realizadas. Arquivos pesados de execução (`.odb`, `.dat`, `.msg`, etc.)
ficam fora do repositório, em `../legacy/`.

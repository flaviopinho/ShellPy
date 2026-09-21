# Referências científicas e estado da validação

## Engineering Structures 253 (2022), 113674

Pinho, Prado e Silva, *Nonlinear static analysis of thin shallow and non-shallow shells using tensor formulation*. DOI: 10.1016/j.engstruct.2021.113674.

O artigo compara duas aproximações de Koiter, séries de Fourier e redução por Karhunen–Loève, incluindo painéis esféricos e conoides parabólicos. A seção 3 informa integração em Matlab e continuação Euler–Newton; portanto, o código Python atual não deve ser considerado automaticamente a implementação original publicada.

| Caso | Local no artigo | Candidato no repositório | Estado |
|---|---|---|---|
| Painel esférico abatido, carga central | Seção 3.1, Figuras 3–5 | `examples/EngineeringStructures113674/shallow_spherical_panel.py` e variante JAX | Parâmetros básicos conferidos: R=1 m, a=b=0,1 m, h=0,001 m, E=206 GPa, nu=0,3. Curva completa ainda não reproduzida. |
| Painel esférico não abatido | Seção 3.2 | `examples/EngineeringStructures113674/non_shallow_spherical_panel.py` | Há dados Abaqus adjacentes; associação das curvas e tolerâncias ainda precisa ser verificada. |
| Conoide parabólico não abatido | Seção 3.3 | Sem associação inequívoca com um script de reprodução nesta pasta | Não confundir com os exemplos de vibração linear de conoides. |

As curvas em arquivos de texto precisam de rastreabilidade quanto ao significado das colunas, unidades e convenções de sinal antes de virarem asserções automáticas. Não foram digitalizados resultados de figuras nem inventadas tolerâncias.

## Composite Structures 389 (2026), 120444

Pinho et al., *A unified Ritz framework for free vibration analysis of shells*. DOI: 10.1016/j.compstruct.2026.120444.

| Caso | Local no artigo | Candidato no repositório |
|---|---|---|
| Cascas com material gradualmente funcional | Seção 4.2.1, Tabela 4 | `examples/CompositeStructures120444/Hiroyuki_Matsunaga_2008_FGM_fsdt7_eas.py` |
| Cilindro isotrópico simplesmente apoiado | Seção 4.2.2, Tabela 5 | `examples/CompositeStructures120444/Amabili2015_eas.py` |
| Painel cilíndrico laminado em balanço | Seção 4.2.3, Tabela 6 | `examples/CompositeStructures120444/cantilevered_cylindrical_panel_laminated_eas.py` |
| Conoide ortotrópico laminado | Seção 4.2.4, Tabela 7 | `examples/CompositeStructures120444/Sadhan_Chakravort_eas_caleb.py` |

### Painel laminado da Tabela 6

O exemplo adota a condição `("S", "F")` em `xi1` para `v1`, `v2` e `v3`, correspondente ao engaste na borda `xi1=0` e à borda oposta livre.

Na Tabela 6, os cinco valores da coluna **Present**, em Hz, são:

| Caso do script | Empilhamento | Frequências publicadas (Hz) |
|---|---|---|
| case_A | [45/-45/-45/45]s | 145,05; 232,21; 748,12; 790,12; 1017,71 |
| case_B | [0/0/30/-30]s | 164,12; 288,74; 584,85; 704,30; 811,62 |
| case_C | [0/45/-45/90]s | 188,62; 236,54; 690,55; 787,17; 959,12 |

Os valores foram conferidos visualmente na página 12 do PDF fornecido. O artigo usa 15 funções por coordenada e campo (1350 graus de liberdade). A execução reduzida com duas funções verifica o funcionamento do exemplo; não demonstra convergência nem reproduz a tabela.

## Verificações automatizadas acrescentadas

- Frequência de flexão de placa fina simplesmente apoiada versus solução analítica.
- Momentos de inércia exatos com densidade uniforme e linear na espessura, em coordenadas não ortogonais, para cinco e seis campos.
- Derivadas das duas bases de Ritz versus diferenças finitas em um domínio deslocado e com comprimentos diferentes.
- Isolamento das leis constitutivas de teorias distintas e limite homogêneo do material gradualmente funcional.
- Tangente condensada JAX versus derivada direcional da força; simetria e força nula na origem, além das comparações NumPy/JAX existentes.

Esses testes verificam propriedades locais e um caso analítico completo. Não substituem a reprodução dos caminhos não lineares, dos modos publicados, a convergência da quadratura ou a validação do terceiro artigo.

## Manuscrito da formulação de 7 parâmetros

O manuscrito fornecido, *Geometrically Nonlinear Analysis of Laminated Composite
Shells Under Large Deformations Using a 7-Parameter Ritz Formulation*, possui
cinco exemplos. Todos estão identificados nos cabeçalhos dos arquivos em
`examples/composite_structures_submitted_paper`.

| Caso | Dados conferidos no manuscrito | Scripts |
|---|---|---|
| Placa retangular [90/0] assimétrica | Seção 3.1; a=9 in, b=1,5 in, h=0,04 in; 384 GL; integração 8x8x8 | `asymmetric_cross_ply_plate_strip_fsdt7_eas_jax.py` e `asymmetric_cross_ply_plate_strip_fsdt6_jax.py` |
| Arco circular não abatido engastado-articulado | Seção 3.2; R=1, h=0,03384, b=2h, abertura de 215 graus; 80 GL; integração 50x1x4 | `clamped_hinged_circular_arch_fsdt6_jax.py` |
| Painel cilíndrico laminado engastado | Seção 3.3; R=12 in, L=5,5 in, beta=0,5 rad, h=0,04 in; laminado (0/90/0/90)s; 864 GL; integração 12x12x12 | `clamped_laminated_cylindrical_panel_fsdt7_eas_jax_sym.py` |
| Hemisfério laminado com furo polar de 18° | Seção 3.4; R=10 in, h=0,08 in; 864 GL; integração 12x12x12 | `pinched_laminated_hemisphere_with_hole_fsdt7_eas_jax.py` e `pinched_laminated_hemisphere_with_hole_fsdt6_jax.py` |
| Casca semicilíndrica engastada sob força concentrada | Seção 3.5; R=1,016 m, L=3,048 m, h=0,03 m; 864 GL; integração 12x12x12 | `clamped_semicylindrical_shell_fsdt6_jax.py` e `clamped_semicylindrical_shell_fsdt7_eas_jax.py` |

As espessuras de `Lamina` são frações normalizadas do intervalo [-1,1]. Por
isso, a placa usa 1,0 para cada uma das duas lâminas e o hemisfério usa 2,0 para
a lâmina única. A espessura física continua sendo 0,04 in e 0,08 in,
respectivamente. Os arquivos recebidos usavam valores físicos também em
`Lamina`, incompatíveis com a validação atual de `LaminateOrthotropicMaterial`.

Pontos numéricos úteis para conferir uma execução completa:

- Placa, formulação de 7 parâmetros: v/h=57,5; 74,0; 80,1; 83,1 para p=1; 2; 3; 4 lb/in², conforme o texto da Seção 3.1.
- Hemisfério em P=160 lb: 6,82 in (7 parâmetros), 6,73 in (6 parâmetros) e 7,08 in na referência LRT56; em P=500 lb, 9,70 in para 7 parâmetros, conforme a Seção 3.4.

O arquivo LRT56 fornecido para o hemisfério termina em aproximadamente P=158,42
lb e deslocamento 7,07 in. Ele valida a vizinhança de P=160 lb, mas não cobre a
continuação até 500 lb. A regularização de Tikhonov `1e-4` estava nos dois
arquivos recebidos e não foi encontrada no texto do manuscrito. Ela permanece
explícita e configurável por `--regularization`; a sensibilidade a esse valor
deve ser registrada antes de usar as curvas no artigo.

No integrador atual, os números passados aos scripts são quantidades de
subintervalos e cada subintervalo recebe uma regra de Gauss de quatro pontos.
Portanto, por exemplo, `--integration 12` gera 48 pontos por coordenada. Essa
convenção não é automaticamente equivalente à expressão “12x12x12 Gauss” do
manuscrito e deve ser incluída no estudo de convergência antes da versão final.

Os modelos Abaqus mencionados pelo autor permanecem fora desta etapa, conforme
solicitado. A próxima validação científica deve executar as curvas com a
discretização integral, comparar os pontos acima e fazer estudos de convergência
em número de funções, quadratura e regularização.


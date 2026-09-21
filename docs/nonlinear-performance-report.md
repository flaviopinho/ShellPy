# Relatório de desempenho da análise não linear

## Escopo e método

Este relatório examina os exemplos FSDT6/JAX e FSDT7-EAS/JAX, a integração
numérica, o corretor de Newton e o `Continuation2`. As medições foram feitas no
Windows 11, com JAX em CPU e 12 processadores lógicos. O script reproduzível é
`benchmarks/profile_nonlinear_pipeline.py`.

Os tempos são de uma execução e variam com carga da máquina, cache do JAX e
BLAS/LAPACK. Eles servem para localizar ordens de grandeza e trabalho repetido;
não são um estudo definitivo de escalabilidade.

## Conclusão principal

O maior custo durante a continuação é a matriz tangente densa obtida pela
Hessiana da energia. Antes desta análise, cada iteração de Newton calculava essa
Hessiana duas vezes: uma dentro do resíduo e outra dentro da Jacobiana. Essa
duplicação já foi removida nos quatro novos exemplos. O resíduo agora usa apenas
a força interna, e a tangente é calculada somente pela Jacobiana.

Para a placa FSDT7-EAS com a discretização do manuscrito, 384 graus de liberdade
e integração 8x8x8, foram medidos:

| Operação | Tempo |
|---|---:|
| Construção da geometria, material e bases | 5,53 s |
| Pré-processamento da quadratura e criação da fábrica JAX | 5,79 s |
| Primeira força+tangente, incluindo compilação | 18,64 s |
| Primeira compilação da função somente de força | 5,22 s |
| Força interna após compilação | 0,168 s |
| Força+tangente após compilação | 8,701 s |
| Aumento observado de memória residente | aproximadamente 1,10 GB |

No código anterior, uma iteração do corretor gastava aproximadamente
`2 x 8,701 = 17,4 s` nas duas Hessianas. Com a correção aplicada, esse trecho
passa a aproximadamente `8,701 + 0,168 = 8,87 s`, uma redução próxima de 49%
antes de considerar a solução do sistema linear.

## Efeito do número de graus de liberdade e da integração

Na formulação atual, a tangente materializada possui N² entradas. A diferenciação
automática também propaga derivadas sobre os pontos de integração da superfície.
O comportamento medido é compatível com um custo dominante próximo de
`N² x nx x ny`, além das operações densas de ordem N³ do continuador.

Com N=96 fixo na placa FSDT7-EAS:

| Quadratura | Força quente | Força+tangente quente | Memória adicional observada |
|---|---:|---:|---:|
| 2x2x2 | 0,0028 s | 0,083 s | 216 MB |
| 8x8x8 | 0,0317 s | 1,046 s | 509 MB |

A coordenada de espessura é integrada durante o pré-processamento para formar
cinco matrizes de momentos constitutivos (`C0` a `C4`). Por isso, `nz` afeta
principalmente a montagem inicial e a memória temporária. Durante Newton, o
custo da integração aparece sobretudo por `nx x ny`.

O hemisfério completo possui N=864 e integração 12x12x12. Essa combinação não
foi executada no perfil para evitar uma medição com risco de esgotar a memória.
Uma extrapolação baseada em `N² nx ny` dá um fator de aproximadamente 11,4 em
relação à placa de N=384 e 8x8 na superfície. Ela sugere que uma tangente pode
levar da ordem de 100 s e exigir vários gigabytes. Isso é uma estimativa, não uma
medição.

## Custos do continuador

O `Continuation2` trabalha com matrizes densas. Em cada iteração de Newton ele:

1. calcula o resíduo;
2. calcula a matriz tangente quando `jacobian_corrector=True`;
3. monta e copia uma matriz aumentada de tamanho `(N+1)x(N+1)`;
4. escala todas as linhas;
5. fatora e resolve o sistema denso.

Depois de cada ponto convergido, ele calcula a estabilidade e uma nova tangente
do caminho. A estabilidade usa todos os autovalores de uma matriz geral. A
tangente usa QR completo e ainda calcula dois determinantes por `slogdet`. Todas
essas operações são aproximadamente cúbicas em N.

Tempos representativos das operações isoladas:

| N | Solução densa | QR completo | Todos os autovalores |
|---:|---:|---:|---:|
| 384 | 0,160 s | 0,078 s | 0,232 s |
| 864 | 0,337 s | 1,065 s | 1,5 a 2,85 s |

O custo real do vetor tangente é maior que a coluna QR, pois os dois `slogdet`
não estão incluídos nela. Para N=384, a Hessiana JAX ainda domina. Para N=864,
QR, autovalores, determinantes e soluções repetidas passam a representar vários
segundos adicionais por ponto.

Após a implementação das opções conservadoras, uma medição adicional com uma
matriz simétrica densa de N=384 produziu:

| Operação | Implementação anterior | Implementação opcional | Ganho |
|---|---:|---:|---:|
| Tangente do caminho | QR completo + determinantes: 0,1186 s | sistema bordado: 0,0503 s | 2,36x |
| Estabilidade | `eigvals`: 0,1056 s | `eigvalsh` com verificação de simetria: 0,0233 s | 4,53x |

Esses valores medem apenas álgebra linear densa e variam com BLAS e processador.
Os testes verificam que a tangente bordada pertence ao mesmo espaço nulo, mantém
a orientação e que os indicadores de estabilidade geral e simétrico coincidem.

## Montagem e integração

A montagem das funções de Ritz ainda percorre todos os graus de liberdade em
Python. Para cada grau de liberdade, valores e primeiras derivadas são avaliados
novamente na malha de quadratura. Como as bases são produtos separáveis, é
possível calcular todos os modos unidimensionais de cada direção uma vez e
formar os produtos por broadcasting. Isso reduziria o tempo de montagem e a
quantidade de arrays temporários.

Na formulação EAS existe outro laço Python sobre os parâmetros aprimorados. A
inversa de `K_aa` é formada explicitamente. Uma fatoração com `solve`, reutilizada
nas condensações, tende a ser mais estável e evita armazenar a inversa explícita.

Reduzir quadratura sem estudo de convergência pode alterar as curvas. Uma opção
segura é permitir `nx`, `ny` e `nz` independentes e medir a convergência de cada
caso. Laminados também se beneficiam de integração por lâmina, com limites nos
interfaces, em vez de aumentar uma quadratura global até capturar as mudanças
de material.

## Gráficos, resultados e crescimento ao longo do ramo

A atualização isolada da deformada levou 0,269 s na placa de 384 GL e 0,679 s no
hemisfério de 864 GL. É menor que a Hessiana, mas torna-se perceptível quando o
corretor fica mais rápido.

Havia dois custos que cresciam com o número de pontos do ramo:

- a cada passo, o gráfico reconstrói as coordenadas de todos os pontos já salvos;
- um novo objeto gráfico é criado para cada marcador azul.

Esses custos foram removidos com `NonlinearAnalysisPlotter`. A classe mantém os
dados incrementais e atualiza um único artista que contém a linha e os marcadores.
Ela também reutiliza a mesma janela e o mesmo eixo 3D. O parâmetro
`update_interval` permite atualizar a deformada a cada 5 ou 10 pontos sem afetar
o cálculo.

O `ResultsWriter` abre e fecha um arquivo JSONL a cada ponto. Como o repositório
está dentro do OneDrive, sincronização e antivírus podem acrescentar latência.
Gravar em blocos, com `flush` periódico, reduz essa interferência mantendo uma
janela pequena de dados ainda não persistidos.

## Melhorias recomendadas

| Prioridade | Alteração | Ganho esperado | Risco científico |
|---|---|---|---|
| 1, aplicada | Usar somente força no resíduo e força+tangente na Jacobiana | aproximadamente 49% do corretor no caso medido | baixo; mesma energia e mesmas derivadas |
| 2, aplicada | API opcional `evaluate(state)` devolve resíduo e Jacobiana juntos | pequeno a grande quando a função anterior calculava a Hessiana nas duas chamadas | baixo; mesmos valores na mesma configuração |
| 3, aplicada | `shell_stability_symmetric` usa `eigvalsh` depois de verificar simetria | 1,7x a 3,1x na verificação de estabilidade medida | baixo para tangentes conservativas; rejeita matriz não simétrica |
| 4, aplicada | Tangente opcional por sistema bordado orientado pela tangente anterior, com retorno automático para QR | relevante para N=864 | baixo; resolve o mesmo espaço nulo e preserva QR nos pontos críticos |
| 5 | Implementar Newton modificado: reutilizar tangente e fatoração enquanto a convergência permanecer adequada | evita várias Hessianas por passo | médio; pode aumentar iterações ou falhar perto de pontos críticos |
| 6, aplicada | Atualizar gráfico e deformada em intervalos configuráveis e reutilizar artistas | grande em ramos longos | nenhum para a solução numérica |
| 7 | Vetorizar a montagem das bases separáveis | reduz pré-processamento | baixo, com comparação bit a bit/tolerância |
| 8 | Separar `nx`, `ny`, `nz` e realizar estudo de convergência por caso | pode reduzir montagem e memória | deve ser validado cientificamente |
| 9 | Usar Newton-Krylov com produtos Hessiana-vetor (`jax.jvp`) sem materializar K | maior possibilidade de ganho para N=864 ou mais | alto; exige precondicionador e nova validação |

## Estratégia sugerida

A próxima etapa deve otimizar o continuador sem mudar a formulação mecânica:

1. substituir a estabilidade geral por um autovalor simétrico e testar os sinais
   nos ramos conhecidos;
2. remover QR e determinantes usando uma equação bordada orientada pela tangente
   anterior;
3. acrescentar Newton modificado com retorno automático ao Newton completo;
4. medir novamente placa e hemisfério reduzidos e comparar todos os pontos da
   curva antes e depois.

Depois disso, a mudança estrutural com maior potencial é Newton-Krylov
matrix-free. Ela evita armazenar a Hessiana N x N e é a direção mais adequada
para modelos de 864 graus de liberdade ou maiores.

## Protótipo Newton-Krylov implementado

`Continuation3` implementa essa etapa sem substituir os continuadores validados.
O corretor pseudo-arclength usa `LinearOperator` e GMRES/LGMRES; a tangente do
caminho também é obtida por um sistema bordado matrix-free. As fábricas JAX de
FSDT6 e FSDT7-EAS podem retornar produtos tangente-vetor com
`include_jvp=True`, calculados por `jax.jvp` sem materializar a Hessiana.

O protótipo inclui tolerância linear adaptativa, reciclagem do subespaço LGMRES,
precondicionador opcional, redução de passo, fallback denso opcional, estabilidade
com `eigsh` e contadores de desempenho. Os testes confirmam os produtos JVP
contra as matrizes tangentes densas das duas teorias e percorrem os dois pontos
limite de uma curva cúbica. Consulte `docs/continuation3.md` antes de aplicar o
continuador a uma curva completa do artigo.

## Reprodução do perfil

```powershell
& ".venv\Scripts\python.exe" -m benchmarks.profile_nonlinear_pipeline --modes 2 4 --integration 4 --dense-sizes 96 216 384
```

Para a placa de 384 graus de liberdade:

```powershell
& ".venv\Scripts\python.exe" -m benchmarks.profile_nonlinear_pipeline --modes 8 --integration 8 --theories fsdt7 --dense-sizes 864
```

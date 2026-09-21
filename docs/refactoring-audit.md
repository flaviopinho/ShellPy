# Diagnóstico inicial da refatoração

Registro histórico da primeira inspeção. Para o estado após as alterações,
consulte `refactoring-summary.md` e `paper-validation.md`.

Base examinada: `f4f52f6418cd307d12a5fd9b3ca2c765bc8903fa`.

Este é um diagnóstico parcial, não uma certificação das formulações.

## Estrutura observada

- Geometria e modelo: `midsurface_geometry`, `mid_surface_domain`, `shell`, `thickness`.
- Aproximações: `displacement_expansion` e `expansions`.
- Materiais: `materials`, com transformações e integração constitutiva distribuídas nas teorias.
- Teorias: `koiter_tensor`, `sanders_koiter`, `fsdt_tensor`, `fsdt5`, `fsdt6`, `fsdt7_eas`.
- Diferenciação automática: `fsdt7_eas_jax` e módulos JAX de `sanders_koiter`.
- Solução e apresentação: `continuationpy` e `utils`.

## Problemas confirmados

1. O cache global identificava funções somente pelo nome. Há funções constitutivas homônimas em diferentes teorias.
2. As chaves dos arrays não distinguiam forma ou dtype; as de escalares confundiam, por exemplo, `1` com `"1"`.
3. Objetos distintos da mesma classe recebiam a mesma chave, independentemente dos parâmetros. Uma troca de material podia reutilizar dados incompatíveis.
4. `requirements.txt` declara o próprio `shellpy` como dependência, consumida por `setup.py`.
5. O README indica `shellpy/tests`, mas os testes estão em `tests`; sua lista de dependências omite JAX.
6. `tests/test_chaching.py` contém medições de tempo sem asserções. A pasta mistura esses scripts, exemplos, testes automatizados e arquivos Maple.
7. Arquivos `_test_*.py` não correspondem ao padrão padrão de descoberta do pytest. Devem ser classificados antes de alterar a coleta.

## Primeira correção local

O cache usa a identidade da função e hashes que distinguem forma, dtype e tipos escalares. Objetos sem contrato de cache e arrays de objetos são recalculados. Isso evita colisões e resultados obsoletos para esses argumentos, mas pode aumentar o tempo de execução. Um contrato explícito de versionamento dos modelos é necessário antes de reativar esse cache.

O cache de métodos ainda pressupõe que o estado da instância não muda durante seu uso; resultados em cache continuam mutáveis. Esses pontos precisam de decisão de API e testes próprios antes de ampliar a correção.

Validação executada: sete testes isolados em `tests/test_cache_regression.py` passaram com Python 3.12.12 e NumPy 2.3.5. As colisões de forma, escalar e objeto foram reproduzidas antes da correção. `git diff --check` não apontou erros de whitespace.

A suíte completa não foi executada: o `python` do PATH pertence ao Inkscape e não possui pytest. Esse ambiente também não corresponde ao NumPy declarado pelo projeto. Não há ainda evidência de preservação dos resultados dos artigos.

## Sequência proposta

1. Preparar ambiente isolado Python 3.12 e registrar dependências efetivamente instaladas; resolver a autorreferência de instalação.
2. Coletar e executar a suíte existente, separando erros de ambiente, coleta e resultados numéricos.
3. Classificar testes rápidos, verificações científicas, benchmarks, exemplos e referências simbólicas; preservar os arquivos durante a migração.
4. Usar as comparações existentes NumPy/JAX de FSDT7 como ponto de partida, acrescentando referências independentes: gradiente da energia, derivada da força, simetria da tangente, estados rígidos admissíveis e condensação EAS.
5. Mapear cada caso dos artigos para entradas, resultado esperado, tolerância e custo. A equivalência NumPy/JAX sozinha não prova a correção física.
6. Extrair componentes compartilhados após demonstrar equivalência, mantendo interfaces públicas durante a migração. Não unificar expressões constitutivas apenas por semelhança textual.
7. Organizar os exemplos por objetivo de análise e teoria; separar reprodução de artigos de demonstrações mínimas.

Informações ainda necessárias para a validação científica: identificação dos artigos e dos casos de referência considerados oficiais, além do status experimental das formulações.

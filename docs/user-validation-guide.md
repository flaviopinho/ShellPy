# Roteiro para verificar as correções e os artigos

Execute os comandos a partir da raiz do repositório, a pasta que contém
`pyproject.toml`. No PowerShell, use o interpretador explicitamente para evitar
o Python do Inkscape:

```powershell
& ".\.venv\Scripts\python.exe" -c "import sys; print(sys.executable)"
```

## 1. Painel laminado da Tabela 6

**Artigo:** Composite Structures 389 (2026), Seção 4.2.3, página numerada 11
(página 12 do PDF). O texto impõe, em `xi1=0`,
`u1=u2=u3=v1=v2=v3=0` e `du3/dxi1=0`. A Tabela 6, na página numerada 12,
publica as cinco primeiras frequências dos três laminados.

**Código:**
`examples/CompositeStructures120444/cantilevered_cylindrical_panel_laminated_eas.py`.
O dicionário `boundary_conditions` usa `("S", "F")` em `xi1` para `v1`, `v2`
e `v3`.

Comparação rápida, com apenas duas funções e quadratura reduzida:

```powershell
& ".\.venv\Scripts\python.exe" -m examples.CompositeStructures120444.cantilevered_cylindrical_panel_laminated_eas --modes 2 --integration 4 4 8
```

Essas execuções são testes de funcionamento. O artigo informa 15 funções por
coordenada e campo, totalizando 1350 graus de liberdade. A execução nominal é:

```powershell
& ".\.venv\Scripts\python.exe" -m examples.CompositeStructures120444.cantilevered_cylindrical_panel_laminated_eas --modes 15 --integration 20 20 8
```

Ela pode consumir bastante tempo e memória. As frequências da coluna
`Present` da Tabela 6 são:

| Caso | Empilhamento | Frequências publicadas (Hz) |
|---|---|---|
| A | `[45/-45/-45/45]s` | 145.05, 232.21, 748.12, 790.12, 1017.71 |
| B | `[0/0/30/-30]s` | 164.12, 288.74, 584.85, 704.30, 811.62 |
| C | `[0/45/-45/90]s` | 188.62, 236.54, 690.55, 787.17, 959.12 |

Antes de considerar a reprodução confirmada, é necessário avaliar a convergência
e os modos correspondentes.

## 2. Módulos de cisalhamento ortotrópicos ignorados

**Artigo:** na mesma Seção 4.2.3, o material especifica
`G12=G13=4.48 GPa` e `G23=1.53 GPa`. Esses valores são independentes e não
devem ser reconstruídos a partir de `E` e `nu`.

**Código corrigido:** `shellpy/materials/orthotropic_material.py` armazena os
valores, e `shellpy/materials/elasticity.py` os coloca diretamente na matriz de
flexibilidade antes da inversão.

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_orthotropic_material.py -v
```

## 3. Colisão entre leis constitutivas de teorias diferentes

Esse era um defeito interno, não uma divergência declarada nos artigos.
Funções homônimas registradas globalmente por `multipledispatch` podiam fazer a
lei FSDT5 ser substituída após importar FSDT6 ou FSDT7. Cada módulo agora possui
seu próprio namespace de despacho.

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_constitutive_dispatch.py -v
```

## 4. Colisões e reutilização indevida do cache

Esse também era um defeito de implementação. A chave antiga não distinguia de
forma segura a função, o tipo escalar, a forma e o `dtype` de arrays nem o estado
de objetos mutáveis. O teste abaixo exercita separadamente cada caso.

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_cache_regression.py -v
```

## 5. Indexação e densidade do laminado

A implementação anterior da densidade média acessava um atributo inexistente,
e a seleção de lâmina falhava em algumas combinações de coordenada escalar e
malha. A convenção atual exige que as espessuras normalizadas cubram `[-1,1]`.

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_laminate_material.py -v
```

## 6. Consistência da teoria de sete parâmetros com JAX

O teste compara força interna e matriz tangente NumPy/JAX, verifica simetria,
força nula no estado nulo e uma derivada direcional por diferenças finitas.

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_fsdt7_eas_numpy_vs_jax.py -v -s
```

Essa comparação detecta inconsistências entre implementações, mas não constitui
sozinha validação física independente.

## 7. Primeiro artigo e caminhos de equilíbrio não lineares

**Artigo:** Engineering Structures 253 (2022), Seção 3, página numerada 5.
O texto informa que as integrais foram obtidas no Matlab e que as equações foram
resolvidas por continuação preditor-corretor Euler-Newton. A Seção 3.1 define o
painel esférico abatido com `R=1 m`, `a=b=0.1 m`, `h=0.001 m`, `E=206 GPa` e
`nu=0.3`.

**Código candidato:**
`examples/EngineeringStructures113674/shallow_spherical_panel.py` contém esses
parâmetros e uma continuação em Python. Ainda falta demonstrar que as curvas,
normalizações, sinais e pontos limites reproduzem as figuras publicadas.

O script é interativo e executa a continuação completa:

```powershell
& ".\.venv\Scripts\python.exe" -m examples.EngineeringStructures113674.shallow_spherical_panel
```

## Verificação conjunta

Todas as correções automatizadas principais:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_cache_regression.py tests/test_constitutive_dispatch.py tests/test_orthotropic_material.py tests/test_laminate_material.py tests/test_inertia_analytical.py tests/test_expansion_contract.py tests/test_fsdt7_eas_numpy_vs_jax.py -v
```

Suíte completa:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```

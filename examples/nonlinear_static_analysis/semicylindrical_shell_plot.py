import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# Leitura dos arquivos
# =============================================================================

# Arquivo ANSYS
ansys_file = "semicylindrical_ansys.txt"

# Arquivo JAX
jax_file = "semicylindrical_shell_jax_10.txt"

# =============================================================================
# Leitura dos dados ANSYS
# =============================================================================

# O arquivo usa ";" como separador
ansys_data = np.loadtxt(ansys_file, delimiter=';')

x_ansys = ansys_data[:, 0]
y_ansys = ansys_data[:, 1]

# =============================================================================
# Leitura dos dados JAX
# =============================================================================

# O arquivo possui cabeçalho e separador TAB
jax_data = np.loadtxt(jax_file, skiprows=1)

x_jax = jax_data[:, 0]
y_jax = jax_data[:, 1]

# =============================================================================
# Escalonamento opcional
# =============================================================================
# Ajuste caso queira colocar as curvas na mesma ordem de grandeza.
# Pelo que parece:
#   - deslocamento JAX está em metros
#   - carga JAX está normalizada ou em outra unidade
#
# Modifique conforme necessário.

x_jax_scaled = x_jax * 1
y_jax_scaled = y_jax * 1

# =============================================================================
# Plotagem
# =============================================================================

plt.figure(figsize=(10, 6))

plt.plot(
    x_ansys,
    y_ansys/1000,
    label='ANSYS',
    linewidth=2
)

plt.plot(
    x_jax_scaled,
    y_jax_scaled,
    '--',
    label='ShellPy/JAX',
    linewidth=2
)

plt.xlabel('Deslocamento')
plt.ylabel('Carga')
plt.title('Comparação das Curvas Carga × Deslocamento')

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
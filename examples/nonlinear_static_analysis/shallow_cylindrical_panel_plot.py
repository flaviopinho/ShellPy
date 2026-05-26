import pandas as pd
import matplotlib.pyplot as plt

# 1. Ler o primeiro arquivo
df1 = pd.read_csv('shallow_cylindrical_panel_jax.txt', sep='\t')

# 3. Ler o terceiro arquivo (Abaqus)
df3 = pd.read_csv('shallow_cylindrical_panel_abaqus_C3D20.txt', sep='\s+', header=None)

# 4. Ler o quarto arquivo (Artigo LRT56)
# Como o arquivo usa vírgula tanto para casas decimais quanto para separar as colunas (seguido de espaço),
# faremos a leitura manual linha a linha para evitar confusões com o pandas.
x_vals = []
y_vals = []
with open('shallow_cylindrical_panel_LRT56_paper.txt', 'r') as f:
    for line in f:
        # Tira espaços e quebras de linha e separa pela vírgula e espaço
        parts = line.strip().split(', ')
        if len(parts) == 2:
            # Substitui a vírgula decimal por ponto e converte para float
            x_vals.append(float(parts[0].replace(',', '.')))
            y_vals.append(float(parts[1].replace(',', '.')))
df4 = pd.DataFrame({0: x_vals, 1: y_vals})

# Configurar a figura
plt.figure(figsize=(10, 6))

# Plotar os dados do Arquivo 1
plt.plot(df1['Deslocamento_uz'], df1['Carga_P'],
         label='Curva de Bifurcação', color='red', linestyle='--')

# Plotar os dados do Arquivo 3 (Abaqus)
plt.plot(df3[0], df3[1],
         label='Resultados Abaqus (C3D20)', color='green', marker='^', markersize=4, linestyle=':')

# Plotar os dados do Arquivo 4 (Artigo)
plt.plot(df4[0], df4[1],
         label='Resultados Artigo (LRT56)', color='purple', marker='s', markersize=3, linestyle='-.')

# Configurar rótulos e título
plt.xlabel('Deslocamento')
plt.ylabel('Carga (P)')
plt.title('Comparação de Resultados: Trajetória de Equilíbrio (4 Curvas)')
plt.legend()
plt.grid(True)

# Salvar
plt.show()
#plt.savefig('comparacao_quatro_arquivos.png')
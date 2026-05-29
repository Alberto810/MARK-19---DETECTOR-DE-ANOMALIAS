import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 

from sklearn.ensemble import IsolationForest 

# -------------------------
# 1. Criando dados fictícios
# -------------------------

np.random.seed(42)

# Dados normais
dados_normais = np.random.normal(
    loc=50,
    scale=5,
    size=200
)

# Anomalias
anomalias = np.array([90, 95, 100, 5, 2])

# Junta tudo
dados = np.concatenate([dados_normais, anomalias])

df = pd.DataFrame({
    "valor": dados
})

# -------------------------
# 2. Criando o modelo
# -------------------------

modelo = IsolationForest(
    contamination=0.03,  # porcentagem estimada de anomalias
    random_state=42
)

# Treina o modelo
modelo.fit(df[["valor"]])

# -------------------------
# 3. Detectando anomalias
# -------------------------

df["anomalia"] = modelo.predict(df[["valor"]])

# Conversão:
#  1  = normal
# -1  = anomalia

# -------------------------
# 4. Separando resultados
# -------------------------

normais = df[df["anomalia"] == 1]
anomalos = df[df["anomalia"] == -1]

# -------------------------
# 5. Visualização
# -------------------------

plt.figure(figsize=(12, 6))

plt.scatter(
    normais.index,
    normais["valor"],
    label="Normal"
)

plt.scatter(
    anomalos.index,
    anomalos["valor"],
    label="Anomalia",
    s=100
)

plt.title("Detector de Anomalias | Isolation Forest")
plt.xlabel("Índice")
plt.ylabel("Valor")
plt.legend()

plt.show()

# -------------------------
# 6. Exibindo anomalias
# -------------------------

print("\nAnomalias detectadas:")
print(anomalos)
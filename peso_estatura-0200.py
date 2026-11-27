# =====================================================
# CASO 48: Predicción de TIEMPO DE CARGA a partir de PESO DE LA PÁGINA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print("Alejandra Rivera Valenzuela")
print("NC = 0200")
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 páginas web)
# Peso de la página en Megabytes (entre 0.5 MB y 10.0 MB)
np.random.seed(42)  # Para que los resultados sean siempre iguales
peso_mb = np.random.uniform(0.5, 10.0, 20)

# Tiempos de carga generados con una fórmula + ruido realista (en segundos)
# Fórmula base: tiempo ≈ 0.8 + 0.65 * peso_mb (0.8s base de servidor + 0.65s por cada MB)
tiempo_carga = 0.8 + 0.65 * peso_mb + np.random.normal(0, 0.3, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Peso_MB': peso_mb,
    'Tiempo_carga_s': tiempo_carga
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (Peso de la página), y = salida (Tiempo de carga)
X = datos[['Peso_MB']]         # debe ser matriz (con doble corchete)
y = datos['Tiempo_carga_s']    # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Tiempo = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Peso_MB")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevo_peso = np.array([[4.5]])  # página web que pesa 4.5 MB
tiempo_predicho = modelo.predict(nuevo_peso)
print(f"\n🌐 Para una página web de 4.5 MB, el tiempo de carga predicho es: {tiempo_predicho[0]:.2f} segundos")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Peso_MB'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Peso_MB'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(0.5, 10.0, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(4.5, tiempo_predicho, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción (4.5 MB)')

plt.title('⏱️ Predicción de Tiempo de Carga a partir del Peso de la Página 0200', fontsize=14, fontweight='bold')
plt.xlabel('Peso de la página (MB)')
plt.ylabel('Tiempo de carga (segundos)')
plt.legend()
plt.tight_layout()
plt.show()
print("Alejandra Rivera Valenzuela NC = 0200")
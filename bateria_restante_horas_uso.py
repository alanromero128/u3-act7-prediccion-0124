# =====================================================
# EJEMPLO 50: Predicción de BATERÍA RESTANTE a partir de HORAS DE USO
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print("Alan Romero 0124")
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 50 dispositivos)
# Horas de uso (entre 0 y 10 horas)
np.random.seed(42)  # Para que los resultados sean siempre iguales
horas_uso = np.random.uniform(0, 10, 50)

# Batería restante generada con una fórmula + ruido realista
# Fórmula base: batería ≈ 100 - 9*(horas_uso)
bateria = 100 - 9 * horas_uso + np.random.normal(0, 3, 50)
bateria = np.clip(bateria, 0, 100)  # Mantener porcentaje realista entre 0% y 100%

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Horas_uso': horas_uso,
    'Bateria_porcentaje': bateria
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (horas de uso), y = salida (batería restante)
X = datos[['Horas_uso']]          # debe ser matriz (con doble corchete)
y = datos['Bateria_porcentaje']   # vector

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
print(f"📐 Fórmula aprendida: Batería = {modelo.intercept_:.2f} + ({modelo.coef_[0]:.2f}) * Horas_uso")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevas_horas = np.array([[5.5]])  # dispositivo con 5.5 horas de uso
bateria_predicha = modelo.predict(nuevas_horas)
print(f"\n🔋 Para un dispositivo con 5.5 horas de uso, la batería predicha es: {bateria_predicha[0]:.2f}%")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Horas_uso'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Horas_uso'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(0, 10, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(5.5, bateria_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('🔋 Predicción de Batería Restante a partir de Horas de Uso', fontsize=14, fontweight='bold')
plt.xlabel('Horas de uso')
plt.ylabel('Batería restante (%)')
plt.legend()
plt.tight_layout()
plt.show()
print("Alan Romero 0124")
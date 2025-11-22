import pandas as pd
import numpy as np

# --- 1. Creación de Datos de Ejemplo (Simulación) ---
# Creamos un DataFrame simulado para el ejemplo.
np.random.seed(42) # Para reproducibilidad
dias = pd.date_range(start='2025-01-01', periods=10)
# Humedad Relativa (HR) simulada: normalmente alta, con algunas caídas
hr_valores = [0.90, 0.88, 0.82, 0.81, 0.89, 0.91, 0.84, 0.80, 0.92, 0.87]
# Producción Diaria (simulada, para referencia)
produccion = [100, 105, 102, 98, 90, 95, 93, 85, 90, 95]

df = pd.DataFrame({
    'Fecha': dias,
    'HR': hr_valores,
    'Produccion_kg': produccion
})

print("--- DataFrame Inicial ---")
print(df)
print("-" * 30)

# --- 2. Aplicación de la Lógica Vectorizada ---

# A. Identificar días con Baja Humedad Relativa (HR < 0.85)

# Esta línea hace la **COMPARACIÓN (el 'if')** para cada fila:
# Se pregunta: ¿df['HR'] es menor que 0.85?
# El resultado es una Serie de Booleanos (True/False).
# La función .astype(int) convierte los:
#    - True  en 1
#    - False en 0
# Esto es donde se realiza la ASIGNACIÓN BINARIA (el 1 o 0).
df['Baja_HR'] = (df['HR'] < 0.85).astype(int)

# B. Aplicar Desfase de 2 Días (El indicador predictivo)

# La función .shift(2) desplaza los valores de 'Baja_HR' dos posiciones hacia abajo.
# La alerta de hoy (fila N) se basa en la Baja_HR de hace dos días (fila N-2).
# Los valores resultantes de las dos primeras filas (que no tienen datos anteriores)
# se rellenan con 0 (fillna(0)), indicando que no hay alerta.
df['Alerta_Produccion'] = df['Baja_HR'].shift(2).fillna(0).astype(int)

print("--- DataFrame con Alerta Predictiva ---")
print(df)
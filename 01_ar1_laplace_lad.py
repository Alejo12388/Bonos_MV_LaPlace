from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


# -------------------------------------------------------------------------
# 0. CONFIGURACIÓN DE RUTAS RELATIVAS (pathlib)
# -------------------------------------------------------------------------
RUTA_BASE = Path(__file__).resolve().parent
RUTA_RESULTADOS = RUTA_BASE / "resultados"
RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# Fijar semilla para reproducibilidad exacta
np.random.seed(42)

# -------------------------------------------------------------------------
# 1. SIMULACIÓN DE PROCESO AR(1) CON CHOQUES ATÍPICOS (OUTLIERS)
# -------------------------------------------------------------------------
T = 150  # Tamaño muestral
c_true = 2.0  # Intercepto verdadero
phi_true = 0.7  # Coeficiente AR(1) verdadero
b_true = 1.5  # Escala de Laplace

# Generar errores de Laplace
errores = np.random.laplace(loc=0, scale=b_true, size=T)

# Simular serie Y_t = c + phi * Y_{t-1} + e_t
Y = np.zeros(T)
Y[0] = c_true / (1 - phi_true)
for t in range(1, T):
	Y[t] = c_true + phi_true * Y[t - 1] + errores[t]

# Introducir 2 observaciones atípicas extremas (choques de mercado / outliers)
Y[30] += 25.0
Y[90] -= 25.0

Y_t = Y[1:]
Y_t1 = Y[:-1]

# -------------------------------------------------------------------------
# 2. ESTIMACIÓN DE PARÁMETROS
# -------------------------------------------------------------------------
# A. Modelo Laplace / LAD: minimiza la suma de desviaciones absolutas
def loss_lad(params):
	c, phi = params
	return np.sum(np.abs(Y_t - (c + phi * Y_t1)))


# Nelder-Mead funciona con la función no suave del valor absoluto.
res_lad = minimize(loss_lad, x0=[1.0, 0.5], method="Nelder-Mead")
c_lad, phi_lad = res_lad.x

# B. Modelo Normal / OLS: solución analítica mediante regresión lineal
phi_ols, c_ols = np.polyfit(Y_t1, Y_t, 1)

# Estimador de la escala b de Laplace
residuos_lad = Y_t - (c_lad + phi_lad * Y_t1)
b_estimado = np.mean(np.abs(residuos_lad))

# -------------------------------------------------------------------------
# 3. RESULTADOS EN CONSOLA
# -------------------------------------------------------------------------
print("=" * 65)
print(" ESTIMACIÓN CON OUTLIERS: LAPLACE (LAD) VS NORMAL (OLS)")
print("=" * 65)
print(f"Valores verdaderos: c = {c_true:.2f}, phi = {phi_true:.2f}\n")
print("1. Modelo Laplace / LAD (robusto ante outliers):")
print(f" - c estimado = {c_lad:.4f}")
print(f" - phi estimado = {phi_lad:.4f}")
print(f" - Escala b estimada = {b_estimado:.4f}\n")
print("2. Modelo Normal / OLS (sensible ante outliers):")
print(f" - c estimado = {c_ols:.4f}")
print(f" - phi estimado = {phi_ols:.4f}\n")

# -------------------------------------------------------------------------
# 4. GRÁFICA COMPARATIVA (diagrama de dispersión y ajuste)
# -------------------------------------------------------------------------
x_vals = np.linspace(np.min(Y_t1), np.max(Y_t1), 200)
y_lad = c_lad + phi_lad * x_vals
y_ols = c_ols + phi_ols * x_vals

plt.figure(figsize=(9, 5))
plt.scatter(
	Y_t1,
	Y_t,
	color="#2b5c8f",
	alpha=0.6,
	edgecolors="k",
	linewidth=0.5,
	label="Datos observados ($Y_{t-1}, Y_t$)",
)
plt.plot(
	x_vals,
	y_lad,
	color="#d9534f",
	linewidth=2.5,
	label=fr"Laplace / LAD (Robusto: $\phi={phi_lad:.2f}$)",
)
plt.plot(
	x_vals,
	y_ols,
	color="#f0ad4e",
	linewidth=2.5,
	linestyle="--",
	label=fr"Normal / OLS (Distorsionado: $\phi={phi_ols:.2f}$)",
)
plt.title(
	"Demostración de Robustez: LAD (Laplace) vs OLS (Normal) ante Outliers",
	fontsize=12,
	fontweight="bold",
)
plt.xlabel("Periodo anterior ($Y_{t-1}$)", fontsize=10)
plt.ylabel("Periodo actual ($Y_t$)", fontsize=10)
plt.legend(loc="upper left", frameon=True)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

ruta_grafica = RUTA_RESULTADOS / "comparacion_laplace_lad_vs_ols.png"
plt.savefig(ruta_grafica, dpi=300)
plt.close()
print(f"¡Éxito! Gráfica guardada en: {ruta_grafica}")


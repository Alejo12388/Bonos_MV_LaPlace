from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# -------------------------------------------------------------------------
# 0. CONFIGURACIÓN DE RUTAS RELATIVAS (pathlib) Y SEMILLA
# -------------------------------------------------------------------------
RUTA_BASE = Path(__file__).resolve().parent
RUTA_RESULTADOS = RUTA_BASE / "resultados"
RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
np.random.seed(123)

# -------------------------------------------------------------------------
# 1. SIMULACIÓN DE UN PROCESO MA(1) CON ERRORES NORMALES
# -------------------------------------------------------------------------
T = 200  # Tamaño muestral (200 observaciones)
theta_true = 0.6  # Coeficiente MA(1) verdadero
sigma_true = 1.0  # Desviación estándar del ruido blanco

# Generar ruido blanco normal e.i.i.d. N(0, 1)
e = np.random.normal(loc=0, scale=sigma_true, size=T + 1)

# Construir la serie Y_t = e_t + theta * e_(t-1)
Y = np.zeros(T)
for t in range(T):
	Y[t] = e[t + 1] + theta_true * e[t]

# -------------------------------------------------------------------------
# 2. FUNCIONES PARA RECURSIÓN Y DERIVADAS EN EL MA(1)
# -------------------------------------------------------------------------
def obtener_residuos_y_derivadas(theta, Y):
	"""Calcula residuos recursivos y sus dos primeras derivadas respecto a theta."""
	T_obs = len(Y)
	e_hat = np.zeros(T_obs + 1)
	de = np.zeros(T_obs + 1)  # Primera derivada
	d2e = np.zeros(T_obs + 1)  # Segunda derivada

	for t in range(1, T_obs + 1):
		# e_t = Y_t - theta * e_(t-1)
		e_hat[t] = Y[t - 1] - theta * e_hat[t - 1]
		# d(e_t)/d(theta) = -e_(t-1) - theta * d(e_(t-1))/d(theta)
		de[t] = -e_hat[t - 1] - theta * de[t - 1]
		# d2(e_t)/d(theta)^2 = -2*d(e_(t-1))/d(theta) - theta*d2(e_(t-1))/d(theta)^2
		d2e[t] = -2.0 * de[t - 1] - theta * d2e[t - 1]

	return e_hat[1:], de[1:], d2e[1:]


def evaluacion_score_y_hessiana(theta, Y):
	"""Calcula el score y la hessiana de la log-verosimilitud respecto a theta."""
	e_vec, de_vec, d2e_vec = obtener_residuos_y_derivadas(theta, Y)
	score = -np.sum(e_vec * de_vec)
	hessiana = -np.sum(de_vec**2 + e_vec * d2e_vec)
	return score, hessiana


# -------------------------------------------------------------------------
# 3. ALGORITMO NUMÉRICO DE NEWTON-RAPHSON
# -------------------------------------------------------------------------
theta_k = 0.1  # Valor inicial (semilla de arranque)
tol = 1e-6  # Tolerancia de convergencia
max_iter = 50  # Máximo de iteraciones
historial_theta = [theta_k]

print("=" * 65)
print(" ESTIMACIÓN MV MA(1): ALGORITMO DE NEWTON-RAPHSON")
print("=" * 65)
print(f"Valor verdadero de theta = {theta_true:.4f}")
print(f"Valor inicial theta_0 = {theta_k:.4f}\n")
print(f"{'Iteración':^10} | {'theta^(k)':^12} | {'Score S(theta)':^15} | {'Paso Delta':^12}")
print("-" * 60)

convergencia = False
for k in range(1, max_iter + 1):
	score, hessiana = evaluacion_score_y_hessiana(theta_k, Y)
	if not np.isfinite(hessiana) or abs(hessiana) < np.finfo(float).eps:
		print("La hessiana no permite continuar con una actualización estable.")
		break

	# Actualización de Newton-Raphson: theta_(k+1) = theta_k - S(theta_k)/H(theta_k)
	delta_theta = score / hessiana
	theta_nuevo = theta_k - delta_theta
	historial_theta.append(theta_nuevo)
	print(f"{k:^10} | {theta_k:^12.6f} | {score:^15.6f} | {delta_theta:^12.6f}")

	if abs(delta_theta) < tol:
		convergencia = True
		theta_k = theta_nuevo
		print("-" * 60)
		print(f"¡CONVERGENCIA ALCANZADA en la iteración {k}!")
		break

	theta_k = theta_nuevo

theta_mle = theta_k
if not convergencia:
	print("Se alcanzó el límite máximo de iteraciones sin convergencia completa.")

# Estimación de la varianza residual sigma^2
e_final, _, _ = obtener_residuos_y_derivadas(theta_mle, Y)
sigma2_mle = np.mean(e_final**2)
print("\nRESULTADOS FINALES:")
print(f" - theta_MV estimado = {theta_mle:.4f} (Valor real = {theta_true:.4f})")
print(f" - sigma^2_MV estimada = {sigma2_mle:.4f} (Valor real = {sigma_true**2:.4f})\n")

# -------------------------------------------------------------------------
# 4. GRÁFICA DE CONVERGENCIA DE NEWTON-RAPHSON
# -------------------------------------------------------------------------
plt.figure(figsize=(9, 4.5))
plt.plot(
	range(len(historial_theta)),
	historial_theta,
	"o-",
	color="#2b5c8f",
	linewidth=2,
	markersize=7,
	label=r"Trayectoria $\theta^{(k)}$",
)
plt.axhline(
	y=theta_true,
	color="#d9534f",
	linestyle="--",
	linewidth=2,
	label=rf"Valor Verdadero ($\theta = {theta_true}$)",
)
plt.axhline(
	y=theta_mle,
	color="#5cb85c",
	linestyle=":",
	linewidth=2,
	label=rf"Estimado MV ($\theta = {theta_mle:.4f}$)",
)
plt.title(
	"Convergencia del Algoritmo Newton-Raphson para el Coeficiente MA(1)",
	fontsize=12,
	fontweight="bold",
)
plt.xlabel("Número de Iteración (k)", fontsize=10)
plt.ylabel(r"Valor del Parámetro $\theta$", fontsize=10)
plt.legend(loc="lower right", frameon=True)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
ruta_grafica = RUTA_RESULTADOS / "convergencia_newton_raphson_ma1.png"
plt.savefig(ruta_grafica, dpi=300)
plt.close()
print(f"¡Éxito! Gráfica de convergencia guardada en: {ruta_grafica}")

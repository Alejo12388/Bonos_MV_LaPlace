import numpy as np

# Solución teórica con cramer
# Sistema reducido para gamma_0, gamma_1 y gamma_2:
#   24 gamma_0 - 12 gamma_1             = 25
#   -5 gamma_0 + 9 gamma_1 + 2 gamma_2 = 0
#   -gamma_0 - 3 gamma_1 + 10 gamma_2  = 0
A = np.array(
	[
		[24, -12, 0],
		[-5, 9, 2],
		[-1, -3, 10],
	],
	dtype=float,
)
b = np.array([25, 0, 0], dtype=float)

det_A = np.linalg.det(A)

# Regla de Cramer: reemplazar cada columna de A por el vector b.
A0, A1, A2 = A.copy(), A.copy(), A.copy()
A0[:, 0] = b
A1[:, 1] = b
A2[:, 2] = b

det_A0 = np.linalg.det(A0)
det_A1 = np.linalg.det(A1)
det_A2 = np.linalg.det(A2)

gamma_0_teorico = det_A0 / det_A
gamma_1_teorico = det_A1 / det_A
gamma_2_teorico = det_A2 / det_A

# Ecuación de Yule-Walker para el rezago 3.
gamma_3_teorico = (
	0.5 * gamma_2_teorico
	+ 0.1 * gamma_1_teorico
	- 0.2 * gamma_0_teorico
)

print("=== RESULTADOS TEÓRICOS (REGLA DE CRAMER) ===")
print(f"det(A) = {det_A:.0f}")
print(
	f"det(A0) = {det_A0:.0f} -> gamma_0 = "
	f"{gamma_0_teorico:.6f} (Fracción: 25/18)"
)
print(
	f"det(A1) = {det_A1:.0f} -> gamma_1 = "
	f"{gamma_1_teorico:.6f} (Fracción: 25/36)"
)
print(
	f"det(A2) = {det_A2:.0f} -> gamma_2 = "
	f"{gamma_2_teorico:.6f} (Fracción: 25/72)"
)
print(f"gamma_3 = {gamma_3_teorico:.6f} (Fracción: -5/144)\n")

# Simulación numérica
np.random.seed(77)
N = 150_000
z = np.random.normal(0, 1, N)
x = np.zeros(N)

# Coeficientes del proceso AR(3).
phi1, phi2, phi3 = 0.5, 0.1, -0.2

for t in range(3, N):
	x[t] = phi1 * x[t - 1] + phi2 * x[t - 2] + phi3 * x[t - 3] + z[t]

# Descartar el periodo inicial
x_sim = x[1000:]


def autocovariance(serie, lag):
	"""Calcula la autocovarianza muestral para el rezago indicado."""
	x_mean = np.mean(serie)
	return np.mean(
		(serie[: len(serie) - lag] - x_mean) * (serie[lag:] - x_mean)
	)


g0_muestral = autocovariance(x_sim, 0)
g1_muestral = autocovariance(x_sim, 1)
g2_muestral = autocovariance(x_sim, 2)
g3_muestral = autocovariance(x_sim, 3)

print("=== COMPARACIÓN: TEÓRICO vs MUESTRAL ===")
print(f"gamma_0: Teórico = {gamma_0_teorico:.6f} | Muestral = {g0_muestral:.6f}")
print(f"gamma_1: Teórico = {gamma_1_teorico:.6f} | Muestral = {g1_muestral:.6f}")
print(f"gamma_2: Teórico = {gamma_2_teorico:.6f} | Muestral = {g2_muestral:.6f}")
print(f"gamma_3: Teórico = {gamma_3_teorico:.6f} | Muestral = {g3_muestral:.6f}")

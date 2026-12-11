import numpy as np

# 1. Datos para la simulación
np.random.seed(123)
T = 1200  # Número de observaciones
mu = 8.0  # Media de la serie original, distinta de cero
rho = 0.6  # Persistencia del proceso AR(1)
sigma = 1.2  # Desviación estándar del choque aleatorio

# 2. Proceso AR(1) original (y_t) con media mu
epsilon = np.random.normal(0, sigma, T)
y = np.zeros(T)
y[0] = mu
for t in range(1, T):
	# AR(1) con media mu: y_t = mu(1-rho) + rho*y_(t-1) + epsilon_t
	y[t] = mu * (1 - rho) + rho * y[t - 1] + epsilon[t]

# 3. Centrar la serie (x_t = y_t - media)
x = y - np.mean(y)

# 4. Función para calcular la autocovarianza
def autocovariance(series, max_lag=5):
	n = len(series)
	mean = np.mean(series)
	res = []
	for s in range(max_lag + 1):
		# Autocovarianza muestral para el rezago s
		cov = np.mean((series[: n - s] - mean) * (series[s:] - mean))
		res.append(cov)
	return np.array(res)


# 5. Calculamos y comparamos ambas autocovarianzas
gamma_y = autocovariance(y, max_lag=5)
# Como x está centrada, calculamos directamente el promedio de x_t*x_(t-s)
r_x = np.array([np.mean(x[: T - s] * x[s:]) for s in range(6)])

# 6. Tabla
print("Lag (s) | Autocovarianza gamma_y(s) | Autocovarianza r_x(s) | Diferencia")
print("-" * 76)
for s in range(6):
	diff = abs(gamma_y[s] - r_x[s])
	print(f" {s} | {gamma_y[s]:.6f} | {r_x[s]:.6f} | {diff:.2e}")

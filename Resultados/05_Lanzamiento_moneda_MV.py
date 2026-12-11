import numpy as np  # Traemos NumPy para simular lanzamientos y hacer cálculos numéricos

# Simulación de la moneda bernouli
np.random.seed(314)  
theta_real = 0.70  # Probabilidad de que salga sello (1)
N = 600  #  lanzamientos

# N lanzamientos: 1 = sello y 0 = cara
lanzamientos = np.random.choice([1, 0], size=N, p=[theta_real, 1 - theta_real])

# Estimador MV
k_sellos = np.sum(lanzamientos)  # cuántos sellos salieron
theta_mle = k_sellos / N  # MLE: proporción de sellos observados

print("=== RESULTADO ANALÍTICO (MLE) ===")
print(f"Lanzamientos totales (N): {N}")
print(f"Sellos obtenidos (k): {k_sellos}")
print(f"Estimador MLE theta_hat = k/N: {theta_mle:.4f} (Verdadero: {theta_real})\n")

# Verificación con MV
# valores candidatos de theta entre 0.01 y 0.99
thetas = np.linspace(0.01, 0.99, 100)

# Log-verosimilitud binomial: k*ln(theta) + (N-k)*ln(1-theta)
log_lik = k_sellos * np.log(thetas) + (N - k_sellos) * np.log(1 - thetas)

# Buscamos el theta que maximiza la log-verosimilitud
theta_grid_max = thetas[np.argmax(log_lik)]
print("=== VERIFICACIÓN NUMÉRICA (GRID SEARCH) ===")
print(f"El valor theta que maximiza la log-verosimilitud es: {theta_grid_max:.2f}")

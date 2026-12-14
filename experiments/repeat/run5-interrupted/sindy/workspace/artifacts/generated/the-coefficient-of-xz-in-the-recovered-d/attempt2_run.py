import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system simulator
def lorenz_deriv(t, state, sigma, rho, beta):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

t_start = 0.0
t_end = 20.0
dt = 0.01
t_eval = np.linspace(t_start, t_end, int((t_end - t_start) / dt) + 1)

sol = solve_ivp(
    fun=lorenz_deriv,
    t_span=(t_start, t_end),
    y0=x0,
    args=(sigma, rho, beta),
    t_eval=t_eval,
    method='RK45'
)

X = sol.y.T  # Shape: (m, 3), columns are x, y, z
m = X.shape[0]
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i] = lorenz_deriv(t_eval[i], X[i], sigma, rho, beta)

# Step 2: Implement the library constructor function up to fifth degree
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library = [np.ones(m)]
    for d in range(1, max_degree + 1):
        for i in range(d + 1):
            for j in range(d - i + 1):
                k = d - i - j
                term = (x**i) * (y**j) * (z**k)
                library.append(term)
                
    Theta = np.column_stack(library)
    return Theta

Theta = polynomial_library(X, max_degree=5)

# Step 3: Implement sparse regression using sequential thresholded least-squares (STLSQ)
def sparsify_coefficients(Theta, X_dot, lambda_val=0.05, max_iter=10):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for j in range(n_targets):
            big_inds = ~small_inds[:, j]
            if np.any(big_inds):
                Xi[big_inds, j] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, j], rcond=None)[0]
                Xi[~big_inds, j] = 0.0
    return Xi

lambda_val = 0.05
Xi = sparsify_coefficients(Theta, X_dot, lambda_val=lambda_val)

# Step 4: Extract the recovered coefficient vector for the y equation (column index 1)
def get_feature_names(max_degree=5):
    names = ["1"]
    for d in range(1, max_degree + 1):
        for i in range(d + 1):
            for j in range(d - i + 1):
                k = d - i - j
                name_parts = []
                if i > 0: name_parts.append(f"x^{i}" if i > 1 else "x")
                if j > 0: name_parts.append(f"y^{j}" if j > 1 else "y")
                if k > 0: name_parts.append(f"z^{k}" if k > 1 else "z")
                names.append("".join(name_parts))
    return names

feature_names = get_feature_names(max_degree=5)
xz_index = feature_names.index("xz")

candidate_result = float(Xi[xz_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
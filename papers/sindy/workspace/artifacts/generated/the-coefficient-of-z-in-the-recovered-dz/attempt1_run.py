import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Lorenz Simulator
def lorenz_system(t, state, sigma, beta, rho):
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
dt = 0.001
t_eval = np.arange(t_start, t_end, dt)

sol = solve_ivp(
    fun=lorenz_system,
    t_span=(t_start, t_end),
    y0=x0,
    t_eval=t_eval,
    args=(sigma, beta, rho),
    method='RK45',
    rtol=1e-10,
    atol=1e-10
)

X = sol.y.T  # Shape (m, 3): columns are x, y, z
m = X.shape[0]

# Compute derivatives X_dot analytically or via finite differences
# Using analytical derivatives is cleaner and exact for the ODE
X_dot = np.zeros_like(X)
for i in range(m):
    x, y, z = X[i]
    X_dot[i, 0] = sigma * (y - x)
    X_dot[i, 1] = x * (rho - z) - y
    X_dot[i, 2] = x * y - beta * z

# Step 2: Feature Library Generator (Polynomials up to 5th order)
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones(n_samples)]
    
    # 1st degree
    for i in range(n_features):
        library.append(X[:, i])
        
    # 2nd degree
    if max_degree >= 2:
        for i in range(n_features):
            for j in range(i, n_features):
                library.append(X[:, i] * X[:, j])
                
    # 3rd degree
    if max_degree >= 3:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    library.append(X[:, i] * X[:, j] * X[:, k])
                    
    # 4th degree
    if max_degree >= 4:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                        
    # 5th degree
    if max_degree >= 5:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        for p in range(l, n_features):
                            library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, p])
                            
    return np.column_stack(library)

Theta = polynomial_library(X, max_degree=5)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares - STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_threshold):
    # Initial least-squares fit
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    # Iterate to eliminate small coefficients
    n_iterations = 10
    for _ in range(n_iterations):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0.0
    return Xi

lambda_threshold = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

# Step 4: Coefficient Extractor
# Find the index corresponding to 'z' in the feature library.
# Library order: 
# 0: 1
# 1: x, 2: y, 3: z
# So index 3 corresponds to z.
# The third column of Xi corresponds to the z equation (dz/dt).
z_index_in_library = 3
dz_dt_column_index = 2

extracted_coefficient = float(Xi[z_index_in_library, dz_dt_column_index])

json.dump({"candidate_result": extracted_coefficient}, open("candidate.json", "w"))
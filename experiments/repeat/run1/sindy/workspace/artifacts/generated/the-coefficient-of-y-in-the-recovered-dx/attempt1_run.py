import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Lorenz System Simulation
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

t_start = 0.0
t_end = 50.0
dt = 0.001
t_eval = np.arange(t_start, t_end, dt)

def lorenz(t, state):
    x, y, z = state
    return [
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ]

sol = solve_ivp(lorenz, [t_start, t_end], x0, t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)
X_states = sol.y.T  # Shape: (N, 3)

# Compute derivatives analytically using the Lorenz equations for accuracy
Xdot = np.zeros_like(X_states)
Xdot[:, 0] = sigma * (X_states[:, 1] - X_states[:, 0])
Xdot[:, 1] = X_states[:, 0] * (rho - X_states[:, 2]) - X_states[:, 1]
Xdot[:, 2] = X_states[:, 0] * X_states[:, 1] - beta * X_states[:, 2]

# Step 2: Library Construction (polynomials up to 5th order)
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones(n_samples)]
    
    # Degree 1
    for i in range(n_features):
        library.append(X[:, i])
        
    # Degree 2
    for i in range(n_features):
        for j in range(i, n_features):
            library.append(X[:, i] * X[:, j])
            
    # Degree 3
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                library.append(X[:, i] * X[:, j] * X[:, k])
                
    # Degree 4
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                for l in range(k, n_features):
                    library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                    
    # Degree 5
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                for l in range(k, n_features):
                    for m in range(l, n_features):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                        
    return np.column_stack(library)

Theta = build_library(X_states, max_degree=5)

# Step 3: Sparse Regression via Sequential Thresholded Least-Squares (STLSQ)
def sparsify_dynamics(Theta, Xdot, lambda_val, max_iter=10, tol=1e-5):
    n_vars = Xdot.shape[1]
    n_terms = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, Xdot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for ind in range(n_vars):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], Xdot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
    return Xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, Xdot, lambda_val)

# Step 4: Extract the recovered coefficient corresponding to the y term in the x-dot equation
# Library columns order:
# 0: 1
# 1: x
# 2: y
# 3: z
# ...
# Therefore, index 2 corresponds to 'y' in the first row equation (x_dot).
candidate_result = float(Xi[2, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
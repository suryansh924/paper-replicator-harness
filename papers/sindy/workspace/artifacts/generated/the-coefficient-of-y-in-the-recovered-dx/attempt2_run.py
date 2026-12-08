import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement
import json

# Step 1: Simulate Lorenz trajectory
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

dt = 0.001
t_span = (0.0, 20.0)
t_eval = np.arange(t_span[0], t_span[1], dt)

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sol = solve_ivp(lorenz, t_span, x0, t_eval=t_eval, method='RK45', rtol=1e-10, atol=1e-10)
X = sol.y.T  # Shape (m, 3): columns are x, y, z
m = X.shape[0]

# Compute time derivatives analytically from states for clean regression
X_dot = np.zeros_like(X)
for i in range(m):
    x, y, z = X[i]
    X_dot[i, 0] = sigma * (y - x)
    X_dot[i, 1] = x * (rho - z) - y
    X_dot[i, 2] = x * y - beta * z

# Step 2: Construct feature library (up to 5th order polynomials)
def build_library(X, max_degree=5):
    m, n = X.shape
    library_columns = [np.ones(m)]
    for d in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            col = np.prod(X[:, combo], axis=1)
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Solve sparse regression using sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05, max_iter=10):
    n_features = Theta.shape[1]
    n_states = X_dot.shape[1]
    
    # Initial least squares fit
    Xi, _, _, _ = np.linalg.lstsq(Theta, X_dot, rcond=None)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind], _, _, _ = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)
            Xi[~big_inds, ind] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05)

# Step 4: Extract coefficient value
# Library order for degree <= 5 with 3 variables (x, y, z):
# 0: 1
# 1: x (index 0 var)
# 2: y (index 1 var)
# 3: z (index 2 var)
# dx/dt equation corresponds to column 0 of Xi.
# The term y corresponds to index 2 in Theta.
candidate_result = float(Xi[2, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
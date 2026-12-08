import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1 (Simulation)
def lorenz_ode(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma_val = 10.0
beta_val = 8.0 / 3.0
rho_val = 28.0
x0 = [-8.0, 7.0, 27.0]

t_start = 0.0
t_end = 20.0
dt = 0.01
t_eval = np.arange(t_start, t_end + dt, dt)

sol = solve_ivp(
    fun=lorenz_ode,
    t_span=(t_start, t_end),
    y0=x0,
    t_eval=t_eval,
    args=(sigma_val, beta_val, rho_val),
    method='RK45'
)

X = sol.y.T  # shape (m, 3)

# Obtain derivative matrix X_dot analytically from state
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    x, y, z = X[i]
    X_dot[i, 0] = sigma_val * (y - x)
    X_dot[i, 1] = x * (rho_val - z) - y
    X_dot[i, 2] = x * y - beta_val * z

# Step 2 (Library Generation)
# Construct polynomial features up to degree 5 manually without sklearn
def polynomial_library(X, degree=5):
    m, n = X.shape
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    features = [np.ones(m)]
    feature_names = ['1']
    
    # Degree 1
    features.extend([x, y, z])
    feature_names.extend(['x', 'y', 'z'])
    
    # Degrees 2 to 5
    from itertools import combinations_with_replacement
    for d in range(2, degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            # combo is a tuple of indices, e.g., (0, 1) for x*y
            col = np.ones(m)
            name_parts = []
            var_names = ['x', 'y', 'z']
            for idx in combo:
                col *= X[:, idx]
                name_parts.append(var_names[idx])
            features.append(col)
            feature_names.append(' '.join(name_parts))
            
    Theta = np.column_stack(features)
    return Theta, feature_names

Theta, feature_names = polynomial_library(X, degree=5)

# Step 3 (Sparse Regression Optimizer - Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_val, max_iter=10):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
    return Xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)

# Step 4 (Extraction of Target Scalar)
# Find the feature index corresponding to 'y' in the generated library
y_idx = feature_names.index('y')

# The first row equation is for x_dot. Extract coefficient for 'y' from Xi[:, 0].
candidate_result = float(Xi[y_idx, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
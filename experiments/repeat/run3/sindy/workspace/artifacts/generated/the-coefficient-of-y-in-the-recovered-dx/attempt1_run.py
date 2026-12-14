import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Lorenz System Simulation
sigma, rho, beta = 10.0, 28.0, 8.0/3.0
t_start, t_end, dt = 0.0, 20.0, 0.01
t_eval = np.arange(t_start, t_end + dt, dt)
x0 = [-8.0, 7.0, 27.0]

def lorenz(t, state):
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

sol = solve_ivp(lorenz, [t_start, t_end], x0, t_eval=t_eval, rtol=1e-12, atol=1e-12)
X = sol.y.T  # Shape (m, 3): columns are x, y, z

# Compute analytic derivatives for the sampled states
m = X.shape[0]
X_dot = np.zeros_like(X)
for i in range(m):
    x_val, y_val, z_val = X[i]
    X_dot[i, 0] = sigma * (y_val - x_val)
    X_dot[i, 1] = x_val * (rho - z_val) - y_val
    X_dot[i, 2] = x_val * y_val - beta * z_val

# Step 2: Library Construction (Polynomial library up to 5th order)
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    library_columns = [np.ones(n_samples)]
    
    # 1st order
    library_columns.extend([x, y, z])
    
    if max_degree >= 2:
        # 2nd order
        library_columns.extend([
            x**2, x*y, x*z, y**2, y*z, z**2
        ])
        
    if max_degree >= 3:
        # 3rd order
        library_columns.extend([
            x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2,
            y**3, y**2*z, y*z**2, z**3
        ])
        
    if max_degree >= 4:
        # 4th order
        library_columns.extend([
            x**4, x**3*y, x**3*z, x**2*y**2, x**2*y*z, x**2*z**2,
            x*y**3, x*y**2*z, x*y*z**2, x*z**3,
            y**4, y**3*z, y**2*z**2, y*z**3, z**4
        ])
        
    if max_degree >= 5:
        # 5th order
        library_columns.extend([
            x**5, x**4*y, x**4*z, x**3*y**2, x**3*y*z, x**3*z**2,
            x**2*y**3, x**2*y**2*z, x**2*y*z**2, x**2*z**3,
            x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*z**4,
            y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
        ])
        
    return np.column_stack(library_columns)

Theta = build_library(X, max_degree=5)

# Step 3: Sparse Regression (Sequential Thresholded Least-Squares - STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_thresh=0.1, max_iter=10, patience=3):
    # Solve Theta * Xi = X_dot using least squares initially
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_thresh
        Xi[small_inds] = 0.0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

Xi = sparsify_jl = sparsify_dynamics(Theta, X_dot, lambda_thresh=0.1)

# Step 4: Extract and write out the target scalar
# The library columns are:
# 0: 1, 1: x, 2: y, 3: z, ...
# The first row equation is dx/dt = sigma*(y - x) = -sigma*x + sigma*y
# Therefore, the coefficient of y in the first row equation corresponds to the entry for y (index 2) in the first column of Xi.
candidate_result = float(Xi[2, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
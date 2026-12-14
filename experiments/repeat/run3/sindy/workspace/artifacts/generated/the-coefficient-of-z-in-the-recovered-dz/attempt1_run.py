import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Numerical simulation of the Lorenz system
sigma = 10.0
rho = 28.0
beta = 8.0 / 3.0
x0 = [-8.0, 7.0, 27.0]

dt = 0.01
t_start = 0.0
t_end = 20.0
t_eval = np.arange(t_start, t_end + dt, dt)

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sol = solve_ivp(lorenz, [t_start, t_end], x0, t_eval=t_eval, method='RK45')
X = sol.y.T  # shape (m, 3)

# Compute derivative snapshots X_dot matching X
m, n = X.shape
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i] = lorenz(t_eval[i], X[i])

# Step 2: Library construction (polynomials up to 5th order)
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    lib = [np.ones((m, 1))]
    
    # Degree 1
    for i in range(n):
        lib.append(X[:, i:i+1])
        
    # Degree 2 to max_degree
    # We can generate combinations recursively or iteratively
    import itertools
    for d in range(2, max_degree + 1):
        for indices in itertools.combinations_with_replacement(range(n), d):
            col = np.prod(X[:, indices], axis=1, keepdims=True)
            lib.append(col)
            
    return np.hstack(lib)

Theta = polynomial_library(X, max_degree=5)

# Step 3: Sparse regression optimizer (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_dot, lambda_threshold=0.1, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.1)

# Step 4: Extract the numerical value corresponding to the coefficient of the z term in the third row equation (dz/dt)
# Find which column in Theta corresponds to 'z' (first order in z, i.e., index corresponding to z)
# Library structure:
# Column 0: 1
# Column 1: x
# Column 2: y
# Column 3: z
z_col_idx = 3

candidate_result = float(Xi[z_col_idx, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
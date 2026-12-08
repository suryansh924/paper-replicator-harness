import numpy as np
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the Lorenz system numerical simulator
def lorenz_system(t, state, sigma=10.0, beta=8.0/3.0, rho=28.0):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_span = (0, 25)
dt = 0.01
t_eval = np.arange(t_span[0], t_span[1] + dt, dt)
initial_state = [-8.0, 7.0, 27.0]

sol = solve_ivp(lorenz_system, t_span, initial_state, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
states = sol.y.T # Shape (N, 3)

# Step 2: Construct the data matrices X and X_dot from the simulated trajectory
X = states
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    X_dot[i] = lorenz_system(t_eval[i], X[i])

# Step 3: Implement the library generator function for polynomial features up to fifth order
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones((n_samples, 1))]
    
    # 1st degree
    library.append(X)
    
    # Higher degrees
    from itertools import combinations_with_replacement
    for d in range(2, max_degree + 1):
        for combs in combinations_with_replacement(range(n_features), d):
            col = np.prod(X[:, combs], axis=1, keepdims=True)
            library.append(col)
            
    return np.hstack(library)

Theta = polynomial_library(X, max_degree=5)

# Step 4: Implement sparse regression (sequential thresholded least-squares)
def sparsify_coefficients(Theta, X_dot, threshold=0.04, max_iter=10, lambda_reg=1e-5):
    n_vars = X_dot.shape[1]
    n_basis = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0
        for ind in range(n_vars):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0
    return Xi

Xi = sparsify_coefficients(Theta, X_dot, threshold=0.04)

# Step 5: Extract the coefficient of the y term in the recovered y-dot equation
# Features order: 1, x, y, z, x^2, xy, xz, y^2, yz, z^2, ...
# Let's find the exact index for 'y'. 
# Columns are: [1, x, y, z, ...]
# So index 0: 1, index 1: x, index 2: y, index 3: z
# Second column of Xi corresponds to dot{y} equation (index 1 in X_dot: [x_dot, y_dot, z_dot])
y_coeff_index = 2
y_equation_index = 1
candidate_result = float(Xi[y_coeff_index, y_equation_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
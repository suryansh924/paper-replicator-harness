import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system numerical integrator
def lorenz(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
initial_state = [-8.0, 7.0, 27.0]

t_span = (0.0, 10.0)
dt = 0.01
t_eval = np.arange(t_span[0], t_span[1] + dt, dt)

sol = solve_ivp(lorenz, t_span, initial_state, args=(sigma, beta, rho), t_eval=t_eval, method='RK45')
X_states = sol.y.T  # shape (N, 3)

# Step 2: Implement data matrix collection for X and X_dot
X = X_states[:-1, :]
# Compute time derivatives using central differences or the lorenz equations evaluated at X
# The spec states data matrices X and X_dot. We can evaluate derivatives directly from the vector field 
# or finite differences. SINDy typically uses derivative data or smooth finite differences. 
# Here we use the vector field evaluated at the sample points as exact derivatives:
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    X_dot[i, :] = lorenz(0, X[i, :], sigma, beta, rho)

# Step 3: Implement the feature library generator function Theta(X) up to fifth-order polynomials
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones((n_samples, 1))]
    
    # Degree 1
    library.append(X)
    
    # Higher degrees
    from itertools import combinations_with_replacement
    for d in range(2, max_degree + 1):
        for comb in combinations_with_replacement(range(n_features), d):
            term = np.prod(X[:, comb], axis=1, keepdims=True)
            library.append(term)
            
    return np.hstack(library)

Theta = build_library(X, max_degree=5)

# Step 4: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_dot, lambda_threshold, n_iterations=10):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(n_iterations):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.1, n_iterations=10)

# Step 5: Extract and output candidate_result
# Library feature mapping for degree 1:
# Theta columns: [1, x, y, z, ...]
# Index 1 corresponds to x.
x_term_index = 1
candidate_result = float(Xi[x_term_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
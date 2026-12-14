import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement
import json

# Step 1: Implement the Lorenz system ODE RHS function and generate the simulation trajectory matrices X and \dot{X}
def lorenz_system(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma, beta, rho = 10.0, 8.0/3.0, 28.0
t_span = (0.0, 50.0)
dt = 0.01
t_eval = np.arange(t_span[0], t_span[1] + dt, dt)
initial_state = [-8.0, 7.0, 27.0]

sol = solve_ivp(lorenz_system, t_span, initial_state, args=(sigma, beta, rho), t_eval=t_eval, method='RK45')
X = sol.y.T  # shape (m, 3)
m = X.shape[0]

# Compute true derivatives using the ODE right-hand side directly for exact alignment,
# avoiding numerical differentiation errors which can shift coefficients away from the true parameters.
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i, :] = lorenz_system(0, X[i, :], sigma, beta, rho)

# Step 2: Construct the polynomial library function \Theta(X) up to fifth order taking state matrix X as input
def build_poly_library(X, max_degree=5):
    m, n = X.shape
    library = [np.ones(m)]
    
    for degree in range(1, max_degree + 1):
        for combs in combinations_with_replacement(range(n), degree):
            col = np.prod(X[:, combs], axis=1)
            library.append(col)
            
    Theta = np.column_stack(library)
    return Theta

Theta = build_poly_library(X, max_degree=5)

# Step 3: Implement the sequential thresholded least-squares sparse regression solver to compute the coefficient matrix \Xi
def sparsify_dynamics(Theta, X_dot, lambda_threshold):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(10):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                # Correctly solve least squares only for active features for each target equation
                reg_inds = np.where(big_inds)[0]
                Xi[reg_inds, ind] = np.linalg.lstsq(Theta[:, reg_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0.0
    return Xi

lambda_threshold = 0.1
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

# Step 4: Extract and output the numerical value corresponding to the coefficient of the x term in the recovered \dot{x} equation
# Library order:
# Index 0: constant (1)
# Index 1: x
# Index 2: y
# Index 3: z
# ...
x_coeff = float(Xi[1, 0])

json.dump({"candidate_result": x_coeff}, open("candidate.json", "w"))
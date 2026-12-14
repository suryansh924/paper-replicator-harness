import json
import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement

# Step 1: Simulate the chaotic Lorenz system
def lorenz_ode(t, state, sigma, beta, rho):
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
t_eval = np.arange(t_start, t_end + 1e-9, dt)

sol = solve_ivp(
    fun=lambda t, s: lorenz_ode(t, s, sigma, beta, rho),
    t_span=(t_start, t_end),
    y0=x0,
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8,
    atol=1e-8
)

X = sol.y.T  # shape (m, 3)

# Compute derivative matrix X_dot using the Lorenz equations directly
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    x, y, z = X[i]
    X_dot[i, 0] = sigma * (y - x)
    X_dot[i, 1] = x * (rho - z) - y
    X_dot[i, 2] = x * y - beta * z

# Step 2: Construct a library of candidate nonlinear functions Theta(X) up to fifth order
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    library_columns = []
    # Constant term
    library_columns.append(np.ones((m, 1)))
    
    for d in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            col = np.prod(X[:, combo], axis=1, keepdims=True)
            library_columns.append(col)
            
    Theta = np.hstack(library_columns)
    return Theta

Theta = polynomial_library(X, max_degree=5)

# Step 3: Sparse regression solver via sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_threshold):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.pinv(Theta).dot(X_dot)
    
    # Iterative thresholding
    for _ in range(10):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.pinv(Theta[:, big_inds]).dot(X_dot[:, ind])
            Xi[~big_inds, ind] = 0.0
            
    return Xi

lambda_threshold = 0.1
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

# Step 4: Extract the coefficient of z in the third row equation (dz/dt)
# Degree 0: 1 term (1) -> index 0
# Degree 1: 3 terms (x, y, z) -> indices 1, 2, 3
z_index = 3 

candidate_result = float(Xi[z_index, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
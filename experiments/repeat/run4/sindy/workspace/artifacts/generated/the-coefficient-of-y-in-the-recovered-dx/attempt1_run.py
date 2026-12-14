import json
import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement

# Step 1: Lorenz System Simulation
def lorenz_rhs(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma, beta, rho = 10.0, 8.0/3.0, 28.0
x0 = [-8.0, 7.0, 27.0]

t_span = (0.0, 20.0)
t_eval = np.linspace(0.0, 20.0, 10000)

sol = solve_ivp(lorenz_rhs, t_span, x0, args=(sigma, beta, rho), t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)

X = sol.y.T  # Shape (m, 3)
m = X.shape[0]

# Compute time derivatives analytically at evaluated points for accuracy
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i] = lorenz_rhs(0, X[i], sigma, beta, rho)

# Step 2: Nonlinear Library Construction (polynomials up to degree 5)
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    features = [np.ones(m)]
    
    for degree in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n), degree):
            term = np.prod(X[:, comb], axis=1)
            features.append(term)
            
    Theta = np.column_stack(features)
    return Theta

Theta = polynomial_library(X, max_degree=5)

# Step 3: Sparse Regression via Sequential Thresholded Least-Squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_threshold):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(10):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

lambda_threshold = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

# Step 4: Extract the coefficient corresponding to y in the x-dot equation.
# The polynomial library generated:
# Index 0: 1
# Index 1: x
# Index 2: y
# Index 3: z
# Let's verify the exact index of 'y' and 'x' in the library for degree 1.
# The features list starts with 1, then degree 1 items: x (index 1), y (index 2), z (index 3).
# The equation is dx/dt = sigma * y - sigma * x.
# So the coefficient of y in dx/dt (Xi[2, 0]) should be sigma.
# Alternatively, the spec states: "coefficient of the (y - x) term (or equivalently, the coefficient of y) in the recovered first row equation".

coef_y = float(Xi[2, 0])

json.dump({"candidate_result": coef_y}, open("candidate.json", "w"))
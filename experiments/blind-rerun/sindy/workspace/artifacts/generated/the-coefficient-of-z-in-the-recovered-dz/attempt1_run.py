import json
import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement

# Step 1: Implement the Lorenz system ODE simulator
def lorenz(t, state, sigma, beta, rho):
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
t_eval = np.arange(t_start, t_end + dt, dt)

sol = solve_ivp(
    fun=lambda t, s: lorenz(t, s, sigma, beta, rho),
    t_span=(t_start, t_end),
    y0=x0,
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8,
    atol=1e-8
)

X = sol.y.T  # Shape: (N, 3)

# Step 2: Compute exact or numerically approximated time derivative matrix X_dot
# Since we know the equations, we can compute exact derivatives or numerical derivatives.
# Let's compute exact derivatives using the Lorenz equations evaluated at X to avoid numerical noise,
# or compute them via finite differences. SINDy typically uses finite differences or analytical derivatives if available.
# Let's use finite differences or the exact rhs function as evaluated at X:
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    X_dot[i] = lorenz(0, X[i], sigma, beta, rho)

# Step 3: Build the library generator function for polynomial terms up to fifth order in x, y, z
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library_columns = []
    feature_names = []
    
    for degree in range(1, max_degree + 1):
        for combs in combinations_with_replacement(range(n_features), degree):
            col = np.prod(X[:, combs], axis=1)
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta

Theta = polynomial_library(X, max_degree=5)

# Step 4: Implement the sparse regression solver (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_threshold=0.1, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least squares fit
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for iter_num in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05)

# Step 5: Extract the scalar value corresponding to the coefficient of the z term in the recovered dz/dt equation.
# Let's find which column/index corresponds to 'z' in the library.
# The library columns are generated in order of degree:
# Degree 1: x (index 0), y (index 1), z (index 2)
# So 'z' is the third feature in the library (index 2).
# Xi has shape (n_library_terms, n_targets), where n_targets = 3 (dx/dt, dy/dt, dz/dt).
# The third column of Xi corresponds to dz/dt.
# Therefore, the coefficient of z in dz/dt is Xi[2, 2].

z_coeff = float(Xi[2, 2])

json.dump({"candidate_result": z_coeff}, open("candidate.json", "w"))
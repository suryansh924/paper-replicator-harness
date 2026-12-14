import json
import numpy as np

# Step 1: Implement the simulator for the stochastically forced 1D logistic map
# $x_{k+1} = \mu x_k (1 - x_k) + \eta_k$ across 10 discrete parameter values of $\mu$.
np.random.seed(42)
mu_values = np.linspace(3.0, 4.0, 10)
n_steps = 1000
burn_in = 100

X_list = []
Mu_list = []
Y_list = []

for mu in mu_values:
    # Generate time series for a given mu
    x = np.zeros(n_steps + burn_in)
    x[0] = 0.5
    eta = np.random.normal(0, 0.001, size=n_steps + burn_in)
    for k in range(n_steps + burn_in - 1):
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta[k]
    
    x_trajectory = x[burn_in:]
    mu_trajectory = mu * np.ones_like(x_trajectory)
    
    # We want to map [x_k, mu] to x_{k+1}
    x_k = x_trajectory[:-1]
    mu_k = mu_trajectory[:-1]
    x_next = x_trajectory[1:]
    
    X_list.append(np.column_stack([x_k, mu_k]))
    Y_list.append(x_next)

X_data = np.vstack(X_list)
Y_data = np.concatenate(Y_list)

# Step 2: Build the candidate library construction function $\Theta(X)$ 
# incorporating polynomial terms of the state and parameter $\mu$ 
# (including the $\mu x$ and $\mu x^2$ terms up to degree 2).
def build_library(data):
    # data columns: [x, mu]
    x = data[:, 0]
    mu = data[:, 1]
    
    library_columns = [
        np.ones_like(x),
        x,
        mu,
        x**2,
        x * mu,
        mu**2,
        x**3,
        (x**2) * mu,
        x * (mu**2),
        mu**3
    ]
    return np.column_stack(library_columns)

Theta = build_library(X_data)

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, Y, lambda_val, max_iter=10, tol=1e-4):
    n_features = Theta.shape[1]
    # Initial least squares fit
    xi = np.linalg.lstsq(Theta, Y, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0
        
        for ind in range(n_features):
            big_inds = ~small_inds[:, ind] if xi.ndim > 1 else ~small_inds
            if not np.any(big_inds):
                continue
            # Re-fit on non-zero coefficients
            xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], Y, rcond=None)[0]
    return xi

# Step 4: Execute the full identification pipeline
lambda_val = 0.01
Xi = sparsify_dynamics(Theta, Y_data, lambda_val)

# Library terms:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x * mu
# 5: mu^2
# ...
# The logistic map expanded is: x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k
# So the coefficient of the \mu x term should correspond to the term x * mu (index 4).

candidate_result = float(Xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
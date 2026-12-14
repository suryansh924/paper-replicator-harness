import json
import numpy as np

# Step 1: Implement the simulator for the stochastically forced 1D logistic map
# $x_{k+1} = \mu x_k (1 - x_k) + \eta_k$ across 10 discrete parameter values of $\mu$.
# Fix overflow by choosing mu values in a stable range (e.g., 2.0 to 3.5 instead of up to 4.0, or gentle initial conditions).
np.random.seed(42)
mu_values = np.linspace(2.5, 3.5, 10)
n_steps = 1000
burn_in = 100

X_list = []
Mu_list = []
Y_list = []

for mu in mu_values:
    x = np.zeros(n_steps + burn_in)
    x[0] = 0.3
    eta = np.random.normal(0, 1e-5, size=n_steps + burn_in)
    for k in range(n_steps + burn_in - 1):
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta[k]
        # Clip to prevent overflow/exploding trajectories if chaotic/unstable
        if np.isnan(x[k+1]) or np.isinf(x[k+1]) or abs(x[k+1]) > 1e4:
            x[k+1] = 0.0
            
    x_trajectory = x[burn_in:]
    mu_trajectory = mu * np.ones_like(x_trajectory)
    
    x_k = x_trajectory[:-1]
    mu_k = mu_trajectory[:-1]
    x_next = x_trajectory[1:]
    
    X_list.append(np.column_stack([x_k, mu_k]))
    Y_list.append(x_next)

X_data = np.vstack(X_list)
Y_data = np.concatenate(Y_list)

# Clean up any potential NaNs or Infs from data
valid_indices = np.isfinite(Y_data) & np.all(np.isfinite(X_data), axis=1)
X_data = X_data[valid_indices]
Y_data = Y_data[valid_indices]

# Step 2: Build the candidate library construction function $\Theta(X)$ 
def build_library(data):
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

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares) with safeguards
def sparsify_dynamics(Theta, Y, lambda_val, max_iter=10):
    n_features = Theta.shape[1]
    # Add small ridge regularization to lstsq to prevent SVD convergence failures
    reg = 1e-8
    Theta_T_Theta = Theta.T @ Theta + reg * np.eye(n_features)
    Theta_T_Y = Theta.T @ Y
    xi = np.linalg.solve(Theta_T_Theta, Theta_T_Y)
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0
        
        big_inds = ~small_inds
        if not np.any(big_inds):
            break
        
        xi_reduced = np.zeros(n_features)
        Theta_sub = Theta[:, big_inds]
        sub_reg = reg * np.eye(np.sum(big_inds))
        sub_solve = np.linalg.solve(Theta_sub.T @ Theta_sub + sub_reg, Theta_sub.T @ Y)
        xi_reduced[big_inds] = sub_solve
        xi = xi_reduced
        
    return xi

# Step 4: Execute the full identification pipeline
lambda_val = 0.001
Xi = sparsify_dynamics(Theta, Y_data, lambda_val)

# Library terms:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x * mu
# 5: mu^2
# The logistic map expanded is: x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k
# So the coefficient of the \mu x term should correspond to the term x * mu (index 4).

candidate_result = float(Xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
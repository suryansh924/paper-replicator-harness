import numpy as np
import scipy.sparse as sp
import json

# Step 1: Implement the stochastic logistic map simulator
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps = 1000
dt_noise = 0.001

X_list = []
Mu_list = []
X_next_list = []

for mu in mu_values:
    x = 0.5 * np.ones(n_steps)
    eta = np.random.normal(0, dt_noise, n_steps)
    for k in range(n_steps - 1):
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta[k]
    
    # Collect transitions: x_k+1 vs x_k and mu
    # We drop the last point for x_next
    X_list.append(x[:-1])
    Mu_list.append(np.full_shifting_like := np.full(n_steps - 1, mu))
    X_next_list.append(x[1:])

X_k = np.concatenate(X_list)
Mu_arr = np.concatenate(Mu_list)
X_next = np.concatenate(X_next_list)

# Step 2: Construct the library builder function
# Candidate library: 1, x, x^2, mu, mu*x, mu*x^2, etc.
def build_library(x, mu):
    ones = np.ones_like(x)
    lib = np.column_stack([
        ones,
        x,
        x**2,
        mu,
        mu * x,
        mu * (x**2),
        mu**2,
        mu**2 * x
    ])
    return lib

Theta = build_library(X_k, Mu_arr)

# Step 3: Implement the sparse regression solver (Sequential Thresholded Least-Squares - STLSQ)
def sparsify_dynamics(Theta, dX, lambda_param=0.01, max_iter=10, tol=1e-4):
    n_samples, n_features = Theta.shape
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_param
        Xi[small_inds] = 0.0
        for ind in range(n_features):
            big_inds = ~small_inds[:, 0] if Xi.ndim > 1 else ~small_inds
            if not np.any(big_inds):
                continue
            Xi[big_inds, 0] = np.linalg.lstsq(Theta[:, big_inds], dX, rcond=None)[0].ravel()
            Xi[~big_inds, 0] = 0.0
    return Xi

# Feature names corresponding to the library columns:
# 0: 1
# 1: x
# 2: x^2
# 3: mu
# 4: mu*x
# 5: mu*x^2
# 6: mu^2
# 7: mu^2*x

Xi = sparsify_dynamics(Theta, X_next, lambda_param=0.005)

# Step 4: Extract the recovered coefficient of the mu*x term
mu_x_index = 4
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
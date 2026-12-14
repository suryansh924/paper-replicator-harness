import numpy as np
import json

# Step 1: Implement the stochastic logistic map simulator
# Ensure stability by picking a range where the logistic map does not violently overflow (e.g., mu up to 4.0, but starting from a safe initial condition and lower noise).
np.random.seed(42)
mu_values = np.linspace(2.0, 3.8, 10)
n_steps = 2000
dt_noise = 1e-4

X_list = []
Mu_list = []
X_next_list = []

for mu in mu_values:
    x = np.zeros(n_steps)
    x[0] = 0.2
    eta = np.random.normal(0, dt_noise, n_steps)
    for k in range(n_steps - 1):
        val = mu * x[k] * (1.0 - x[k]) + eta[k]
        # Clip to prevent overflow/explosion
        x[k+1] = np.clip(val, -1e3, 1e3)
    
    # Discard transient
    burn_in = 200
    X_list.append(x[burn_in:-1])
    Mu_list.append(np.full(n_steps - 1 - burn_in, mu))
    X_next_list.append(x[burn_in+1:])

X_k = np.concatenate(X_list)
Mu_arr = np.concatenate(Mu_list)
X_next = np.concatenate(X_next_list)

# Step 2: Construct the library builder function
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
def sparsify_dynamics(Theta, dX, lambda_param=0.01, max_iter=10):
    # Clean data to avoid inf/nan before regression
    valid = np.isfinite(dX) & np.all(np.isfinite(Theta), axis=1)
    Theta_clean = Theta[valid]
    dX_clean = dX[valid]
    
    n_samples, n_features = Theta_clean.shape
    Xi = np.linalg.lstsq(Theta_clean, dX_clean, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_param
        Xi[small_inds] = 0.0
        for ind in range(n_features):
            big_inds = ~small_inds
            if not np.any(big_inds):
                continue
            Xi[big_inds] = np.linalg.lstsq(Theta_clean[:, big_inds], dX_clean, rcond=None)[0]
            Xi[~big_inds] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_next, lambda_param=0.001)

# Step 4: Extract the recovered coefficient of the mu*x term
mu_x_index = 4
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
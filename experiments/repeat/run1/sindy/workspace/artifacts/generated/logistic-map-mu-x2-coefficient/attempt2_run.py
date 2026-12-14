import numpy as np
import json

# Step 1: Simulate the 1D logistic map with stochastic forcing across discrete parameter values mu
# Ensure stable simulation by bounding or keeping mu in a valid range (e.g., [2.5, 3.8]) and using smaller noise/initial transient discard.
np.random.seed(42)
mu_values = np.linspace(2.5, 3.8, 30)
n_steps = 300

X_list = []
X_prime_list = []
mu_list = []

for mu in mu_values:
    # Start from a random initial condition in (0, 1)
    x = 0.2
    # Discard transient
    for _ in range(50):
        eta = np.random.normal(0, 1e-4)
        x = mu * x * (1.0 - x) + eta
        x = np.clip(x, 0.0, 1.0)
        
    for k in range(n_steps):
        eta = np.random.normal(0, 1e-4)
        x_next = mu * x * (1.0 - x) + eta
        # Keep states safely inside bounded region to prevent overflow
        x_next = np.clip(x_next, -0.5, 1.5)
        
        X_list.append(x)
        X_prime_list.append(x_next)
        mu_list.append(mu)
        
        x = x_next

# Step 2: Construct the data matrices X and X'
X_state = np.array(X_list)
X_prime = np.array(X_prime_list)
mu_arr = np.array(mu_list)

# Step 3: Build the candidate library matrix Theta(X, mu) incorporating polynomial functions of x and mu up to degree 2
def build_library(x, mu, max_deg=3):
    features = []
    for d_mu in range(max_deg + 1):
        for d_x in range(max_deg + 1 - d_mu):
            features.append((mu**d_mu) * (x**d_x))
    return np.column_stack(features)

Theta = build_library(X_state, mu_arr, max_deg=3)

# Step 4: Implement sparse regression solver (sequential thresholded least-squares) with robust least squares
def sparsify_dynamics(Theta, X_prime, lambda_threshold):
    # Initial least-squares fit using lstsq for numerical stability
    Xi, _, _, _ = np.linalg.lstsq(Theta, X_prime, rcond=None)
    n_terms = Theta.shape[1]
    
    for iteration in range(10):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        for ind in range(n_terms):
            if not small_inds[ind]:
                big_inds = ~small_inds
                Xi[big_inds], _, _, _ = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=None)
                Xi[~big_inds] = 0
    return Xi

# Identify which column corresponds to mu * x^2 (d_mu = 1, d_x = 2)
feature_index = None
idx = 0
for d_mu in range(4):
    for d_x in range(4 - d_mu):
        if d_mu == 1 and d_x == 2:
            feature_index = idx
        idx += 1

# Step 5: Execute identification pipeline
lambda_threshold = 0.01
Xi = sparsify_dynamics(Theta, X_prime, lambda_threshold)

coeff_mu_x2 = float(Xi[feature_index])

json.dump({"candidate_result": coeff_mu_x2}, open("candidate.json", "w"))
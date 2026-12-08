import json
import numpy as np

# Step 1: Implement the stochastic logistic map simulation
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps = 1000
X_list = []
X_next_list = []
MU_list = []

for mu in mu_values:
    x = 0.5
    # Warm up
    for _ in range(100):
        eta = np.random.normal(0, 0.001)
        x = mu * x * (1 - x) + eta
        x = np.clip(x, 0, 1)
    
    trajectory = []
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.001)
        x_next = mu * x * (1 - x) + eta
        trajectory.append(x)
        X_list.append(x)
        X_next_list.append(x_next)
        MU_list.append(mu)
        x = x_next
        x = np.clip(x, 0, 1)

X_arr = np.array(X_list)
MU_arr = np.array(MU_list)
Y_arr = np.array(X_next_list)

# Step 2: Build the candidate library builder function
def build_library(x, mu):
    # Library terms: 1, x, mu, x^2, mu*x, mu*x^2, etc. up to degree 2 in x and degree 1 in mu
    ones = np.ones_like(x)
    lib = [
        ones,
        x,
        mu,
        x**2,
        mu * x,
        mu * (x**2)
    ]
    return np.column_stack(lib)

Theta = build_library(X_arr, MU_arr)

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, Y, lambda_val):
    # Initial least-squares fit
    Xi = np.linalg.lstsq(Theta, Y, rcond=None)[0]
    
    # Iterative thresholding
    n_features = Theta.shape[1]
    for _ in range(10):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(n_features):
            big_inds = ~small_inds[:, ind] if Xi.ndim > 1 else ~small_inds
            # If all are zero, keep at least one or handle
            if not np.any(big_inds):
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], Y, rcond=None)[0]
            Xi[~big_inds, ind] = 0
    return Xi

lambda_val = 0.01
Xi = sparsify_dynamics(Theta, Y_arr, lambda_val)

# Step 4: Execute identification pipeline and extract the recovered coefficient of mu * x^2
# Library mapping:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu * x
# 5: mu * x^2
mu_x2_index = 5
candidate_result = float(Xi[mu_x2_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
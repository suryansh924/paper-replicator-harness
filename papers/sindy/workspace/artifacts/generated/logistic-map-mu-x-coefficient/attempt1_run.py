import json
import numpy as np

# Step 1: Implement data simulator for the stochastic logistic map
np.random.seed(42)
mu_values = np.linspace(3.5, 3.9, 10)
n_steps = 2000
X_list = []
X_next_list = []
MU_list = []

for mu in mu_values:
    x = 0.5
    trajectory = []
    for _ in range(n_steps + 100): # burn-in 100 steps
        eta = np.random.normal(0, 0.001)
        x = mu * x * (1.0 - x) + eta
        trajectory.append(x)
    trajectory = np.array(trajectory[100:])
    for k in range(len(trajectory) - 1):
        X_list.append(trajectory[k])
        X_next_list.append(trajectory[k+1])
        MU_list.append(mu)

X_arr = np.array(X_list)
X_next_arr = np.array(X_next_list)
MU_arr = np.array(MU_list)

# Step 2: Construct the library builder function
def build_library(x, mu):
    # Features up to degree 2 containing x and mu cross terms
    # Library: [1, x, mu, x^2, x*mu, mu^2]
    ones = np.ones_like(x)
    Theta = np.column_stack([
        ones,
        x,
        mu,
        x**2,
        x * mu,
        mu**2
    ])
    return Theta

Theta = build_library(X_arr, MU_arr)

# Step 3: Implement sparse regression solver (Sequential Thresholded Least-Squares - STLSQ)
def sparsify_dynamics(Theta, X_next, lambda_thresh=0.01, max_iter=10):
    # Solve Theta * xi = X_next using least squares initially
    xi, _, _, _ = np.linalg.lstsq(Theta, X_next, rcond=None)
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_thresh
        xi[small_inds] = 0.0
        for ind in range(Theta.shape[1]):
            if not small_inds[ind]:
                # Re-fit on non-zero indices
                nonzero_inds = ~small_inds
                xi_nonzero, _, _, _ = np.linalg.lstsq(Theta[:, nonzero_inds], X_next, rcond=None)
                xi = np.zeros(Theta.shape[1])
                xi[nonzero_inds] = xi_nonzero
    return xi

xi = sparsify_dynamics(Theta, X_next_arr, lambda_thresh=0.005)

# Library columns: 0: 1, 1: x, 2: mu, 3: x^2, 4: x*mu, 5: mu^2
# The logistic map is x_{k+1} = mu * x - mu * x^2 + eta
# So the coefficient of the mu*x (or x*mu) term should correspond to index 4.
candidate_result = float(xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
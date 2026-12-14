import json
import numpy as np

# Step 1: Implement the true 1D logistic map simulation with stochastic forcing
# to generate time-series trajectories across 10 discrete values of the parameter mu.
np.random.seed(42)

mu_values = np.linspace(0.1, 4.0, 10)
n_steps_per_mu = 1000
noise_std = 0.001

X_list = []
X_prime_list = []

for mu in mu_values:
    # Initial condition
    x = 0.5
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1.0 - x) + eta
        trajectory.append(x_next)
    
    trajectory = np.array(trajectory)
    # Collect state x_k and parameter mu as features, and x_{k+1} as target
    # The spec states: "X represents the state and parameter values"
    # For a parameterized library, we include both x and mu (and their combinations).
    x_k = trajectory[:-1]
    mu_k = np.full_like(x_k, mu)
    x_next = trajectory[1:]
    
    for k in range(len(x_k)):
        X_list.append([x_k[k], mu_k[k]])
        X_prime_list.append([x_next[k]])

X = np.array(X_list)          # Shape (N, 2): columns are [x, mu]
X_prime = np.array(X_prime_list) # Shape (N, 1)

# Step 2: Construct the library matrix Theta(X) containing candidate functions of x and mu,
# specifically including the mu*x and mu*x^2 terms.
# Let columns of X be x and mu.
x_col = X[:, 0:1]
mu_col = X[:, 1:2]

# Build polynomial library up to degree 3 in x and including mu interactions
# Terms: 1, x, x^2, x^3, mu, mu*x, mu*x^2, mu*x^3, mu^2, ...
library_terms = [
    np.ones_like(x_col),
    x_col,
    x_col**2,
    x_col**3,
    mu_col,
    mu_col * x_col,
    mu_col * (x_col**2),
    mu_col * (x_col**3),
    mu_col**2,
    mu_col**2 * x_col,
    mu_col**2 * (x_col**2)
]
Theta = np.hstack(library_terms)

# Step 3: Assemble the target state matrix X' from the time-shifted trajectory data
# (Already done as X_prime)

# Step 4: Perform sparse regression (sequential thresholded least-squares) to solve 
# for the coefficient matrix Xi mapping Theta(X) to X'
def sparsify_dynamics(Theta, X_prime, threshold=0.05, max_iter=10, lambda_reg=1e-5):
    # Initial least squares with ridge regularization
    n_samples, n_features = Theta.shape
    Xi = np.linalg.pinv(Theta.T @ Theta + lambda_reg * np.eye(n_features)) @ (Theta.T @ X_prime)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0.0
        for ind in range(X_prime.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.pinv(Theta[:, big_inds].T @ Theta[:, big_inds] + lambda_reg * np.eye(np.sum(big_inds))) @ (Theta[:, big_inds].T @ X_prime[:, ind])
            Xi[~big_inds, ind] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_prime, threshold=0.01, max_iter=10)

# Step 5: Extract and output the recovered scalar coefficient of the mu*x term 
# from the sparse coefficient vector corresponding to the logistic map update equation.
# Let's identify which index corresponds to mu*x.
# Library order:
# 0: 1
# 1: x
# 2: x^2
# 3: x^3
# 4: mu
# 5: mu*x
# 6: mu*x^2
# ...
mu_x_index = 5
candidate_result = float(Xi[mu_x_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
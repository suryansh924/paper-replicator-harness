import json
import numpy as np

# Step 1: Implement the true 1D logistic map simulation with stochastic forcing
# to generate time-series trajectories across 10 discrete values of the parameter mu.
np.random.seed(42)

mu_values = np.linspace(0.5, 3.5, 10)
n_steps_per_mu = 10000
noise_std = 1e-6

X_list = []
X_prime_list = []

for mu in mu_values:
    x = 0.2
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1.0 - x) + eta
        trajectory.append(x_next)
    
    trajectory = np.array(trajectory)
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
x_col = X[:, 0:1]
mu_col = X[:, 1:2]

# Library terms: polynomial terms in x and mu up to degree 3
library_terms = []
term_indices = {}
idx = 0
for p_mu in range(4):
    for p_x in range(4):
        library_terms.append((mu_col**p_mu) * (x_col**p_x))
        if p_mu == 1 and p_x == 1:
            mu_x_index = idx
        idx += 1

Theta = np.hstack(library_terms)

# Step 3: Assemble the target state matrix X' from the time-shifted trajectory data
# (Already done as X_prime)

# Step 4: Perform sparse regression (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_prime, threshold=0.005, max_iter=20):
    Xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0.0
        for ind in range(X_prime.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind], _, _, _ = np.linalg.lstsq(Theta[:, big_inds], X_prime[:, ind], rcond=None)
            Xi[~big_inds, ind] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_prime, threshold=0.005, max_iter=20)

# Step 5: Extract and output the recovered scalar coefficient of the mu*x term
candidate_result = float(Xi[mu_x_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
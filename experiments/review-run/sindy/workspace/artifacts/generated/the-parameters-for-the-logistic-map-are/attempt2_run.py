import json
import numpy as np

# Step 1: Simulate the stochastically forced 1D logistic map across 10 discrete parameter values of mu
np.random.seed(42)
mu_values = np.linspace(3.5, 3.9, 10)
n_steps_per_mu = 500
noise_std = 0.0001

X_list = []
X_prime_list = []

for mu in mu_values:
    x = 0.4
    for _ in range(100):  # transient
        x = mu * x * (1 - x)
        x = np.clip(x, 0.01, 0.99)
    
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1 - x) + eta
        x_next = np.clip(x_next, 0.0, 1.0)
        trajectory.append(x_next)
        x = x_next
        
    for k in range(n_steps_per_mu):
        xk = trajectory[k]
        mu_k = mu
        x_next = trajectory[k+1]
        X_list.append([xk, mu_k])
        X_prime_list.append(x_next)

X = np.array(X_list)
X_prime = np.array(X_prime_list)

# Step 2: Construct the candidate library matrix Theta(X) containing polynomial terms
# The true equation is x_{k+1} = mu * x - mu * x^2 + eta
# So terms needed are: x, mu*x, mu*x^2 (or similar polynomial terms)
def build_library(X, degree=3):
    x = X[:, 0]
    mu = X[:, 1]
    library = []
    # Let's include powers up to degree 3 in x, and cross terms with mu
    for d_mu in range(0, 2):
        for d_x in range(0, degree + 1):
            if d_mu + d_x <= 3 and (d_mu > 0 or d_x > 0):
                library.append((mu**d_mu) * (x**d_x))
    return np.column_stack(library), [f"mu^{d_mu} x^{d_x}" for d_mu in range(0, 2) for d_x in range(0, degree + 1) if d_mu + d_x <= 3 and (d_mu > 0 or d_x > 0)]

Theta, lib_names = build_library(X, degree=3)

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_prime, lambda_sparse=0.01, max_iter=20):
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    n_features = Theta.shape[1]
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_sparse
        xi[small_inds] = 0
        big_inds = ~small_inds
        if not np.any(big_inds):
            break
        xi[big_inds] = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=None)[0]
    return xi, lib_names

# Step 4: Execute identification pipeline
xi, names = sparsify_dynamics(Theta, X_prime, lambda_sparse=0.01)

# Step 5: Write out as candidate_result the recovered coefficient value corresponding to the mu*x term.
# Let's find the index corresponding to "mu^1 x^1" (which is mu * x).
target_idx = names.index("mu^1 x^1")
candidate_result = float(xi[target_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
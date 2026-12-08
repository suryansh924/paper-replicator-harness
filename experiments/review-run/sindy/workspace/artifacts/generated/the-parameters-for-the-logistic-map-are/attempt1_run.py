import json
import numpy as np

# Step 1: Simulate the stochastically forced 1D logistic map across 10 discrete parameter values of mu
np.random.seed(42)
mu_values = np.linspace(3.6, 3.9, 10)
n_steps_per_mu = 200
dt_noise = 0.001

X_list = []
X_prime_list = []

for mu in mu_values:
    x = 0.5
    for _ in range(50):  # transient
        x = mu * x * (1 - x) + np.random.normal(0, dt_noise)
        x = np.clip(x, 0.0, 1.0)
    
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, dt_noise)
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
def build_library(X, degree=2):
    x = X[:, 0]
    mu = X[:, 1]
    library = [np.ones_like(x)]
    # Degree 1
    library.append(x)
    library.append(mu)
    if degree >= 2:
        # Degree 2
        library.append(x**2)
        library.append(x * mu)
        library.append(mu**2)
    if degree >= 3:
        # Degree 3
        library.append(x**3)
        library.append((x**2) * mu)
        library.append(x * (mu**2))
        library.append(mu**3)
    return np.column_stack(library)

Theta = build_library(X, degree=2)

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_prime, lambda_sparse=0.005, max_iter=10, tol=1e-5):
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_sparse
        xi[small_inds] = 0
        for ind in range(Theta.shape[1]):
            big_inds = ~small_inds
            if np.any(big_inds):
                xi[big_inds] = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=None)[0]
    return xi

# Step 4: Execute identification pipeline
xi = sparsify_dynamics(Theta, X_prime, lambda_sparse=0.01)

# Step 5: Extract coefficient for the mu*x term
# Library columns: [1, x, mu, x^2, mu*x, mu^2]
# The target coefficient is mu*x, which corresponds to index 4.
candidate_result = float(xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
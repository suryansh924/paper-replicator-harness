import json
import numpy as np

# Step 1: Data Generation Module
# Simulate 1D stochastically forced logistic map across 10 discrete parameter values of mu.
# Equation: x_{k+1} = \mu x_k (1 - x_k) + \eta_k
np.random.seed(42)

mu_values = np.linspace(2.5, 4.0, 10)
n_steps = 1000
x_all = []
mu_all = []
x_next_all = []

for mu in mu_values:
    # Initial condition
    x = 0.2
    # Warmup to bypass transient
    for _ in range(100):
        eta = np.random.normal(0, 1e-3)
        x = mu * x * (1 - x) + eta
        x = np.clip(x, 0.0, 1.0)
        
    trajectory = [x]
    for _ in range(n_steps):
        eta = np.random.normal(0, 1e-3) # small stochastic forcing
        x_next = mu * x * (1 - x) + eta
        trajectory.append(x_next)
        x = x_next
        
    trajectory = np.array(trajectory)
    x_curr = trajectory[:-1]
    x_next = trajectory[1:]
    
    x_all.append(x_curr)
    x_next_all.append(x_next)
    mu_all.append(np.full_like(x_curr, mu))

X_data = np.concatenate(x_all)
Mu_data = np.concatenate(mu_all)
X_next_data = np.concatenate(x_next_all)

# Step 2: Library Construction Module
# Build candidate function library matrix Theta(X) including polynomial terms in x
# and combinations with \mu (specifically \mu x, \mu x^2, etc.)
# Library terms: [1, x, x^2, x^3, \mu, \mu x, \mu x^2, \mu x^3]
def build_library(x, mu):
    ones = np.ones_like(x)
    lib = [
        ones,
        x,
        x**2,
        x**3,
        mu,
        mu * x,
        mu * x**2,
        mu * x**3
    ]
    return np.column_stack(lib)

Theta = build_library(X_data, Mu_data)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares - STLSQ)
def sparsify_dynamics(Theta, X_prime, lambda_thresh):
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    n_features = Theta.shape[1]
    for _ in range(10):
        small_inds = np.abs(xi) < lambda_thresh
        xi[small_inds] = 0.0
        for ind in range(n_features):
            big_inds = ~small_inds[:, 0] if xi.ndim > 1 else ~small_inds
            if np.sum(big_inds) == 0:
                continue
            xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=None)[0]
    return xi

# Run STLSQ with an appropriate threshold to isolate active terms
lambda_thresh = 0.01
Xi = sparsify_dynamics(Theta, X_next_data, lambda_thresh)

# Step 4: Target Extraction
# Library columns order:
# 0: 1
# 1: x
# 2: x^2
# 3: x^3
# 4: \mu
# 5: \mu x
# 6: \mu x^2
# 7: \mu x^3
# The logistic map equation is x_{k+1} = \mu x - \mu x^2 + \eta_k
# So the coefficient of the \mu x term should be at index 5.

mu_x_index = 5
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
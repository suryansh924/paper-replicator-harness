import json
import numpy as np

# Step 1: Simulate the 1D stochastically forced logistic map across 10 discrete parameter values of mu
np.random.seed(42)
mu_values = np.linspace(2.5, 4.0, 10)
n_steps = 2000
transient = 200

X_list = []
Mu_list = []
X_next_list = []

for mu in mu_values:
    x = 0.5
    # Burn-in transient
    for _ in range(transient):
        eta = np.random.normal(0, 0.005)
        x = mu * x * (1.0 - x) + eta
        x = np.clip(x, 0.0, 1.0)
    
    # Data collection
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.005)
        x_next = mu * x * (1.0 - x) + eta
        
        X_list.append(x)
        Mu_list.append(mu)
        X_next_list.append(x_next)
        
        x = x_next
        x = np.clip(x, 0.0, 1.0)

X = np.array(X_list)
Mu = np.array(Mu_list)
X_next = np.array(X_next_list)

# Step 2: Construct the candidate library matrix Theta(X, mu) containing polynomial functions up to degree 3
# Terms: 1, x, mu, x^2, mu*x, mu^2, x^3, mu*x^2, mu^2*x, mu^3, etc.
def build_library(x, mu, max_degree=3):
    library = []
    # Degree 0
    library.append(np.ones_like(x))
    # Degree 1
    library.append(x)
    library.append(mu)
    # Degree 2
    library.append(x**2)
    library.append(mu * x)
    library.append(mu**2)
    # Degree 3
    library.append(x**3)
    library.append(mu * x**2)
    library.append(mu**2 * x)
    library.append(mu**3)
    
    return np.column_stack(library)

Theta = build_library(X, Mu)

# Identify index of the 'mu * x' term
# Columns order:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu * x
# 5: mu^2
# 6: x^3
# 7: mu * x^2
# 8: mu^2 * x
# 9: mu^3
mu_x_idx = 4

# Step 3: Perform sparse regression (sequential thresholded least-squares)
def sparsify_coefficients(Theta, X_next, lambda_thresh=0.01, max_iter=10):
    w = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(w) < lambda_thresh
        w[small_inds] = 0
        for ind in range(Theta.shape[1]):
            if not small_inds[ind]:
                w_sub = np.linalg.lstsq(Theta[:, ~small_inds], X_next, rcond=None)[0]
                w = np.zeros(Theta.shape[1])
                w[~small_inds] = w_sub
    return w

Xi = sparsify_coefficients(Theta, X_next, lambda_thresh=0.005)

# Step 4: Extract the coefficient of the mu * x term
candidate_result = float(Xi[mu_x_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
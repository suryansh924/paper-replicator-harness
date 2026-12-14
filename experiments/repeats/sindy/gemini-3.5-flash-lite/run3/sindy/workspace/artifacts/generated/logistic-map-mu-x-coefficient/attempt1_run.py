import json
import numpy as np

# Step 1: Simulate stochastically forced 1D logistic map trajectories across 10 discrete parameter values of mu.
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)  # Active dynamical regime spanning chaos
n_steps = 2000
X_list = []
X_next_list = []
mu_list = []

for mu in mu_values:
    x = 0.5
    # Burn-in
    for _ in range(100):
        eta = np.random.normal(0, 0.001)
        x = mu * x * (1 - x) + eta
        x = np.clip(x, 0, 1)
        
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.001) # Small stochastic forcing
        x_next = mu * x * (1 - x) + eta
        X_list.append(x)
        X_next_list.append(x_next)
        mu_list.append(mu)
        x = x_next
        x = np.clip(x, 0, 1)

X = np.array(X_list)
X_next = np.array(X_next_list)
Mu = np.array(mu_list)

# Step 2: Construct candidate library matrix Theta(X, mu)
# Terms include polynomial terms in x and parameter interactions (specifically mu*x, mu*x^2, etc.)
# Let's build a library of features: 1, x, x^2, x^3, mu, mu*x, mu*x^2, mu*x^3, etc.
def build_library(x, mu):
    ones = np.ones_like(x)
    return np.column_stack([
        ones,
        x,
        x**2,
        x**3,
        mu,
        mu * x,
        mu * x**2,
        mu * x**3,
        mu**2,
        mu**2 * x
    ])

Theta = build_library(X, Mu)

# Step 3: Set up and solve sparse regression problem X_next = Theta * Xi using sequential thresholded least-squares (STLSQ)
def sparsify_coefficients(Theta, X_next, lambda_thresh=0.01, max_iter=10, tol=1e-5):
    n_features = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_thresh
        Xi[small_inds] = 0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            if not np.any(big_inds):
                break
            Xi[big_inds] = np.linalg.lstsq(Theta[:, big_inds], X_next, rcond=None)[0]
            Xi[small_inds] = 0
            
    return Xi

Xi = sparsify_coefficients(Theta, X_next, lambda_thresh=0.005)

# Step 4: Extract the coefficient of the mu*x term from the recovered sparse coefficient vector Xi
# Our library columns:
# 0: 1
# 1: x
# 2: x^2
# 3: x^3
# 4: mu
# 5: mu*x
# 6: mu*x^2
# 7: mu*x^3
# 8: mu^2
# 9: mu^2*x

mu_x_index = 5
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
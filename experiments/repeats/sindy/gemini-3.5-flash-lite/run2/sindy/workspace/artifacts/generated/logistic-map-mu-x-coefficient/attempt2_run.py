import json
import numpy as np

# Step 1: Simulate stochastically forced logistic map trajectories sampled at 10 discrete parameter values of \mu.
np.random.seed(42)
mu_values = np.linspace(3.5, 3.9, 10)
n_steps_per_mu = 1000
noise_std = 0.001

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    # Initial state
    x = 0.5
    for _ in range(200):  # burn-in
        eta = np.random.normal(0, noise_std)
        x = mu * x * (1.0 - x) + eta
        x = max(0.0, min(1.0, x))
    
    # Collect training data after burn-in
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1.0 - x) + eta
        X_list.append(x)
        X_next_list.append(x_next)
        Mu_list.append(mu)
        x = max(0.0, min(1.0, x_next))

X = np.array(X_list)
X_next = np.array(X_next_list)
Mu = np.array(Mu_list)

# Step 2: Construct the data matrices X and X' across sampled parameter values
# (Already done via X and X_next lists)

# Step 3: Build candidate library matrix Theta(X) containing polynomial functions of x and mu up to degree 2
# The logistic map expanded is: x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k
# So terms should include x, mu, x^2, x*mu, mu^2, etc.
library_columns = [
    np.ones_like(X),
    X,
    Mu,
    X**2,
    X * Mu,
    Mu**2,
    X**3,
    (X**2) * Mu,
    X * (Mu**2),
    Mu**3
]
feature_names = ['1', 'x', 'mu', 'x^2', 'x*mu', 'mu^2', 'x^3', 'x^2*mu', 'x*mu^2', 'mu^3']
Theta = np.column_stack(library_columns)

# Step 4: Perform sparse regression (sequential thresholded least-squares) on X_next = Theta * Xi
def sparsify_coefficients(Theta, X_prime, threshold=0.01, max_iter=10):
    w = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(w) < threshold
        w[small_inds] = 0.0
        active_inds = ~small_inds
        if not np.any(active_inds):
            break
        Theta_sub = Theta[:, active_inds]
        w_sub = np.linalg.lstsq(Theta_sub, X_prime, rcond=None)[0]
        w = np.zeros(Theta.shape[1])
        w[active_inds] = w_sub
    return w

Xi = sparsify_coefficients(Theta, X_next, threshold=0.02)

# Step 5: Extract and output the coefficient of the \mu x term
mu_x_index = feature_names.index('x*mu')
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
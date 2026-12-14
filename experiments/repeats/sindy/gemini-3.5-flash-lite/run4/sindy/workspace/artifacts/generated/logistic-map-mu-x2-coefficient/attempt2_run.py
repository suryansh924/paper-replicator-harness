import json
import numpy as np

# Step 1: Implement the 1D logistic map simulator with stochastic forcing
# across 10 discrete parameter values of mu to generate training state trajectories.
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)

X_all = []
X_next_all = []

for mu in mu_values:
    # Generate a trajectory starting from an initial condition
    x = 0.2
    traj = []
    for k in range(500):
        eta = np.random.normal(0, 0.0001)
        x_next = mu * x * (1.0 - x) + eta
        traj.append((x, x_next, mu))
        x = x_next
    
    for t in traj:
        X_all.append([t[0], t[2]]) # state x, parameter mu
        X_next_all.append(t[1])

X_all = np.array(X_all)
X_next_all = np.array(X_next_all)

# Step 2: Construct the candidate library matrix Theta(X) incorporating polynomial combinations of state x and parameter mu.
# Features: [1, x, mu, x^2, mu*x, mu*(x^2)]
x_col = X_all[:, 0]
mu_col = X_all[:, 1]

Theta = np.column_stack([
    np.ones_like(x_col),
    x_col,
    mu_col,
    x_col**2,
    mu_col * x_col,
    mu_col * (x_col**2)
])

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_next, lambda_thresh=0.005, max_iter=10):
    # Initial least-squares fit
    xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_thresh
        xi[small_inds] = 0.0
        not_small = ~small_inds
        if not np.any(not_small):
            break
        xi_sub = np.linalg.lstsq(Theta[:, not_small], X_next, rcond=None)[0]
        xi = np.zeros(Theta.shape[1])
        xi[not_small] = xi_sub
    return xi

Xi = sparsify_dynamics(Theta, X_next_all, lambda_thresh=0.005)

# Step 4: Extract and output the coefficient of the mu*x^2 term from the identified coefficient vector
# Library columns:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu*x
# 5: mu*x^2
coeff_mu_x2 = float(Xi[5])

json.dump({"candidate_result": coeff_mu_x2}, open("candidate.json", "w"))
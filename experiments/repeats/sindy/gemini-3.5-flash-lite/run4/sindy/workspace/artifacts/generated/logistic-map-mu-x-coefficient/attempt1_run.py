import json
import numpy as np

np.random.seed(42)

# Step 1: Simulate stochastically forced logistic map trajectories
# 10 discrete parameter values of \mu across the relevant range [3.6, 4.0] (or similar chaotic regime).
mu_values = np.linspace(3.6, 4.0, 10)
n_steps_per_mu = 1000
x_initial = 0.2
noise_std = 0.001

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = x_initial
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1 - x) + eta
        trajectory.append(x_next)
        x = x_next
    
    traj = np.array(trajectory)
    x_k = traj[:-1]
    x_next_k = traj[1:]
    mu_k = np.full_like(x_k, mu)
    
    X_list.append(x_k)
    X_next_list.append(x_next_k)
    Mu_list.append(mu_k)

X_all = np.concatenate(X_list)
X_next_all = np.concatenate(X_next_list)
Mu_all = np.concatenate(Mu_list)

# Step 2: Construct the candidate library matrix \Theta(X, \mu)
# Polynomial functions up to degree 2 (e.g., 1, x, mu, x^2, mu*x, mu*x^2, etc.)
# We want polynomial terms in x and mu up to degree 2.
Theta_cols = [
    np.ones_like(X_all),
    X_all,
    Mu_all,
    X_all**2,
    Mu_all * X_all,
    Mu_all * (X_all**2),
    Mu_all**2
]
# Let's map out indices to know which one corresponds to mu*x
# Indices:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu * x
# 5: mu * x^2
# 6: mu^2

Theta = np.column_stack(Theta_cols)

# Step 3: Construct the target matrix X_{k+1}
Y = X_next_all

# Step 4: Solve the sparse regression problem using Sequential Thresholded Least Squares (STLSQ)
# SINDy algorithm: iteratively solve least squares and threshold small coefficients.
lambda_threshold = 0.01
max_iter = 10
n_features = Theta.shape[1]

Xi = np.linalg.lstsq(Theta, Y, rcond=None)[0]

for _ in range(max_iter):
    small_inds = np.abs(Xi) < lambda_threshold
    Xi[small_inds] = 0.0
    for ind in range(n_features):
        if not small_inds[ind]:
            # Re-solve for non-zero indices
            nonzero_inds = ~small_inds
            Xi[nonzero_inds] = np.linalg.lstsq(Theta[:, nonzero_inds], Y, rcond=None)[0]
            Xi[small_inds] = 0.0

# Step 5: Write out as candidate_result the coefficient of the \mu x term
# From our construction:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu * x  <-- index 4
mu_x_index = 4
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
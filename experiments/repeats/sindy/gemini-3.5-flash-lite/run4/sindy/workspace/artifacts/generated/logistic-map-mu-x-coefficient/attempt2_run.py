import json
import numpy as np

np.random.seed(42)

# Step 1: Simulate stochastically forced logistic map trajectories
# 10 discrete parameter values of \mu across a stable/bounded regime (e.g., [2.0, 3.5] or similar) 
# to avoid the overflow issues encountered when mu is in the chaotic regime [3.6, 4.0] without bounds/clipping.
mu_values = np.linspace(2.5, 3.5, 10)
n_steps_per_mu = 1000
x_initial = 0.2
noise_std = 0.0001

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = x_initial
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1 - x) + eta
        # Clip to prevent overflow/explosion in simulation
        x_next = np.clip(x_next, -10.0, 10.0)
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
Theta_cols = [
    np.ones_like(X_all),
    X_all,
    Mu_all,
    X_all**2,
    Mu_all * X_all,
    Mu_all * (X_all**2),
    Mu_all**2
]

Theta = np.column_stack(Theta_cols)

# Step 3: Construct the target matrix X_{k+1}
Y = X_next_all

# Step 4: Solve the sparse regression problem using Sequential Thresholded Least Squares (STLSQ)
lambda_threshold = 0.005
max_iter = 10
n_features = Theta.shape[1]

Xi = np.linalg.lstsq(Theta, Y, rcond=None)[0]

for _ in range(max_iter):
    small_inds = np.abs(Xi) < lambda_threshold
    Xi[small_inds] = 0.0
    nonzero_inds = ~small_inds
    if np.any(nonzero_inds):
        Xi[nonzero_inds] = np.linalg.lstsq(Theta[:, nonzero_inds], Y, rcond=None)[0]
        Xi[small_inds] = 0.0

# Step 5: Write out as candidate_result the coefficient of the \mu x term
# Indices:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu * x  <-- index 4
mu_x_index = 4
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
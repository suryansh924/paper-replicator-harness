import json
import numpy as np

# Step 1: Simulate the stochastically forced 1D logistic map across 10 discrete parameter values mu
np.random.seed(42)
mu_values = np.linspace(3.0, 3.9, 10)
n_steps = 1000
x_all = []
mu_all = []
x_next_all = []

for mu in mu_values:
    x = 0.5  # initial condition
    traj = []
    for k in range(n_steps):
        eta_k = np.random.normal(0, 0.001)  # small stochastic forcing
        x_next = mu * x * (1.0 - x) + eta_k
        traj.append((x, mu, x_next))
        x = x_next
    # Use a portion of the trajectory to avoid transients
    for x_k, mu_k, x_kp1 in traj[100:]:
        x_all.append(x_k)
        mu_all.append(mu_k)
        x_next_all.append(x_kp1)

x_arr = np.array(x_all)
mu_arr = np.array(mu_all)
X_prime = np.array(x_next_all)

# Step 2: Construct the data matrix Theta(X, mu) containing candidate polynomial functions
# Library: [1, x, mu, x^2, mu*x, mu*x^2, ...] up to degree 2
Theta = np.column_stack([
    np.ones_like(x_arr),
    x_arr,
    mu_arr,
    x_arr**2,
    mu_arr * x_arr,
    mu_arr * (x_arr**2)
])

feature_names = ['1', 'x', 'mu', 'x^2', 'mu*x', 'mu*x^2']

# Step 3: Implement sequential thresholded least-squares sparse regression (STLSQ)
lambda_thresh = 0.05
Xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]

for _ in range(10):
    small_inds = np.abs(Xi) < lambda_thresh
    Xi[small_inds] = 0.0
    for j in range(Theta.shape[1]):
        big_inds = ~small_inds[:, j] if Xi.ndim > 1 else ~small_inds
        if np.any(big_inds):
            Theta_sub = Theta[:, big_inds]
            Xi_sub = np.linalg.lstsq(Theta_sub, X_prime, rcond=None)[0]
            Xi[big_inds, j] = Xi_sub if Xi.ndim > 1 else Xi_sub
            Xi[~big_inds, j] = 0.0

# Step 4: Extract and output the recovered coefficient corresponding to the mu*x term
mu_x_index = feature_names.index('mu*x')
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
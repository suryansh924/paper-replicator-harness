import json
import numpy as np

# Step 1: Simulate the stochastically forced 1D logistic map across 10 discrete parameter values for mu
np.random.seed(42)
mu_values = np.linspace(3.0, 3.8, 10)  # Safe range where logistic map does not overflow
n_steps_per_mu = 500
noise_mag = 0.0001

X_list = []
X_prime_list = []
MU_list = []

for mu in mu_values:
    # Initialize x in a stable region
    x = 0.4
    trajectory = []
    for k in range(n_steps_per_mu + 100):  # warm-up
        eta = np.random.normal(0, noise_mag)
        x_next = mu * x * (1.0 - x) + eta
        # Clip to prevent overflow/inf/NaN if trajectory escapes or diverges
        x_next = np.clip(x_next, -10.0, 10.0)
        if k >= 100:
            trajectory.append(x_next)
        x = x_next
    
    traj = np.array(trajectory)
    x_k = traj[:-1]
    x_next_k = traj[1:]
    mu_k = np.full_like(x_k, mu)
    
    X_list.append(x_k)
    X_prime_list.append(x_next_k)
    MU_list.append(mu_k)

x_data = np.concatenate(X_list)
x_prime_data = np.concatenate(X_prime_list)
mu_data = np.concatenate(MU_list)

# Step 2: Construct the library matrix Theta(X) consisting of polynomial candidate functions of x and mu up to quadratic degree
Theta = np.column_stack([
    np.ones_like(x_data),
    x_data,
    mu_data,
    x_data**2,
    x_data * mu_data,
    mu_data**2
])

# Clean any potential NaNs or infs from data/library
valid_idx = np.isfinite(x_prime_data) & np.all(np.isfinite(Theta), axis=1)
x_prime_data = x_prime_data[valid_idx]
Theta = Theta[valid_idx]

X_prime = x_prime_data

# Step 3 & 4: Set up and solve the regression problem using sequential thresholded least-squares (STLSQ)
xi, residuals, rank, s = np.linalg.lstsq(Theta, X_prime, rcond=None)

# Sequential thresholded least squares (STLSQ) with safe ridge/lstsq updates
threshold = 0.05
max_iter = 10
for _ in range(max_iter):
    small_inds = np.abs(xi) < threshold
    xi[small_inds] = 0.0
    reg_inds = ~small_inds
    if not np.any(reg_inds):
        break
    xi_new = np.zeros_like(xi)
    xi_new[reg_inds], _, _, _ = np.linalg.lstsq(Theta[:, reg_inds], X_prime, rcond=None)
    xi = xi_new

# Step 5: Extract and output the coefficient of the mu*x term
# Library columns order: [1, x, mu, x^2, x*mu, mu^2]
# Index 4 corresponds to x*mu (which is mu*x)
mu_x_coeff = float(xi[4])

json.dump({"candidate_result": mu_x_coeff}, open("candidate.json", "w"))
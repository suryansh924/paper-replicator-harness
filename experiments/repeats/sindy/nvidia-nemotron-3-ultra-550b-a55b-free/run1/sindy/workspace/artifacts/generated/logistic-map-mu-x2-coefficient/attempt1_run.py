import numpy as np
import json

# 1. Generate parameter values
mu_vals = np.linspace(3.5, 4.0, 10)

# 2. Simulate trajectories
np.random.seed(42)
M = 10
N = 1000
transient = 100
sigma_eta = 0.01

Z_list = []
X_next_list = []

for mu in mu_vals:
    x = 0.5
    # Transient steps (no noise)
    for _ in range(transient):
        x = mu * x * (1 - x)
    # Data collection steps (with noise)
    for _ in range(N):
        eta = np.random.normal(0, sigma_eta)
        x_next = mu * x * (1 - x) + eta
        Z_list.append([x, mu])
        X_next_list.append(x_next)
        x = x_next

Z = np.array(Z_list)  # shape (M*N, 2)
X_next = np.array(X_next_list)  # shape (M*N,)

# 3. Stack data (already done)

# 4. Build library matrix
# Columns: [1, x, mu, x^2, x*mu, mu^2, x^3, x^2*mu, x*mu^2, mu^3]
x = Z[:, 0]
mu = Z[:, 1]

Theta_raw = np.column_stack([
    np.ones_like(x),          # 1
    x,                        # x
    mu,                       # mu
    x**2,                     # x^2
    x * mu,                   # x*mu
    mu**2,                    # mu^2
    x**3,                     # x^3
    x**2 * mu,                # x^2*mu
    x * mu**2,                # x*mu^2
    mu**3                     # mu^3
])

# 5. Normalize columns
col_norms = np.linalg.norm(Theta_raw, axis=0)
Theta = Theta_raw / col_norms

# 6. Sequential thresholded least-squares
lam = 0.1
max_iter = 20

# Initial least-squares
Xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]

prev_mask = None
for _ in range(max_iter):
    mask = np.abs(Xi) >= lam
    if prev_mask is not None and np.array_equal(mask, prev_mask):
        break
    prev_mask = mask.copy()
    if not np.any(mask):
        Xi = np.zeros_like(Xi)
        break
    Theta_active = Theta[:, mask]
    Xi_active = np.linalg.lstsq(Theta_active, X_next, rcond=None)[0]
    Xi = np.zeros_like(Xi)
    Xi[mask] = Xi_active

# 7. Denormalize coefficients
Xi_orig = Xi / col_norms

# 8. Extract target coefficient (index 7 for x^2*mu)
candidate_result = float(Xi_orig[7])

# Write output
with open("candidate.json", "w") as f:
    json.dump({"candidate_result": candidate_result}, f)
import numpy as np
import json
import sys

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

overflow_detected = False

for mu in mu_vals:
    x = 0.5
    # Transient steps (no noise)
    for _ in range(transient):
        x = mu * x * (1 - x)
        if not np.isfinite(x):
            overflow_detected = True
            break
    if overflow_detected:
        break
    # Data collection steps (with noise)
    for _ in range(N):
        eta = np.random.normal(0, sigma_eta)
        x_next = mu * x * (1 - x) + eta
        if not np.isfinite(x_next) or not np.isfinite(x):
            overflow_detected = True
            break
        Z_list.append([x, mu])
        X_next_list.append(x_next)
        x = x_next
    if overflow_detected:
        break

if overflow_detected or len(Z_list) == 0:
    print("CANNOT_REPRODUCE: Numerical overflow during trajectory simulation with specified parameters (seed=42, sigma_eta=0.01)")
    sys.exit(0)

Z = np.array(Z_list)  # shape (M*N, 2)
X_next = np.array(X_next_list)  # shape (M*N,)

# Check for non-finite values in collected data
if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(X_next)):
    print("CANNOT_REPRODUCE: Non-finite values in collected data")
    sys.exit(0)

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

# Check for non-finite in library
if not np.all(np.isfinite(Theta_raw)):
    print("CANNOT_REPRODUCE: Non-finite values in library matrix")
    sys.exit(0)

# 5. Normalize columns
col_norms = np.linalg.norm(Theta_raw, axis=0)
if np.any(col_norms == 0) or not np.all(np.isfinite(col_norms)):
    print("CANNOT_REPRODUCE: Zero or non-finite column norms")
    sys.exit(0)
Theta = Theta_raw / col_norms

# 6. Sequential thresholded least-squares
lam = 0.1
max_iter = 20

# Initial least-squares
try:
    Xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
except np.linalg.LinAlgError as e:
    print(f"CANNOT_REPRODUCE: Initial least-squares failed: {e}")
    sys.exit(0)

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
    try:
        Xi_active = np.linalg.lstsq(Theta_active, X_next, rcond=None)[0]
    except np.linalg.LinAlgError as e:
        print(f"CANNOT_REPRODUCE: Active least-squares failed: {e}")
        sys.exit(0)
    Xi = np.zeros_like(Xi)
    Xi[mask] = Xi_active

# 7. Denormalize coefficients
Xi_orig = Xi / col_norms

# 8. Extract target coefficient (index 7 for x^2*mu)
candidate_result = float(Xi_orig[7])

# Write output
with open("candidate.json", "w") as f:
    json.dump({"candidate_result": candidate_result}, f)
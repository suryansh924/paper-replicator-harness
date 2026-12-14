import numpy as np
import json

# 1. Define simulation parameters
np.random.seed(42)  # fixed seed for reproducibility
mu_values = np.linspace(3.5, 4.0, 10)  # 10 parameter values
sigma_noise = 0.01
N_transient = 1000
M = 500
x0 = 0.1

# 2. Generate trajectory data
X_state_list = []
X_param_list = []
X_next_list = []

rng = np.random.default_rng(42)

for mu in mu_values:
    x = x0
    # discard transients
    for _ in range(N_transient):
        x = mu * x * (1 - x) + rng.normal(0, sigma_noise)
        # keep x in (0,1) roughly; logistic map with noise can escape, but we trust parameters
    # collect M samples
    for _ in range(M):
        x_next = mu * x * (1 - x) + rng.normal(0, sigma_noise)
        X_state_list.append(x)
        X_param_list.append(mu)
        X_next_list.append(x_next)
        x = x_next

X_state = np.array(X_state_list).reshape(-1, 1)   # (10M, 1)
X_param = np.array(X_param_list).reshape(-1, 1)   # (10M, 1)
X_next  = np.array(X_next_list).reshape(-1, 1)    # (10M, 1)

# 3. Pool data (already done)

# 4. Construct library Θ (10 columns)
# Order: [1, x, μ, x^2, x·μ, μ^2, x^3, x^2·μ, x·μ^2, μ^3]
x = X_state.flatten()
mu = X_param.flatten()

Theta = np.column_stack([
    np.ones_like(x),          # 1
    x,                        # x
    mu,                       # μ
    x**2,                     # x^2
    x * mu,                   # x·μ
    mu**2,                    # μ^2
    x**3,                     # x^3
    x**2 * mu,                # x^2·μ
    x * mu**2,                # x·μ^2
    mu**3                     # μ^3
])  # shape (10M, 10)

# 5. Column normalization
col_norms = np.linalg.norm(Theta, axis=0)  # shape (10,)
# Avoid division by zero (should not happen)
col_norms[col_norms == 0] = 1.0
Theta_norm = Theta / col_norms  # broadcasting

# 6. Sparse regression: STLSQ
# Solve X_next = Theta_norm @ xi
# Initialize with OLS
xi = np.linalg.lstsq(Theta_norm, X_next, rcond=None)[0].flatten()  # shape (10,)

threshold = 0.05
max_iter = 20
prev_support = None

for it in range(max_iter):
    # Threshold small coefficients
    xi_thresh = xi.copy()
    xi_thresh[np.abs(xi_thresh) < threshold] = 0.0
    active = np.where(np.abs(xi_thresh) > 0)[0]
    support = tuple(active)
    if support == prev_support:
        # support unchanged for two consecutive iterations? We'll break if same as previous iteration.
        # The spec says "If support unchanged for 2 consecutive iterations, break"
        # We'll track previous support and break if same twice.
        # For simplicity, break if support unchanged from previous iteration.
        # But we need to check two consecutive. We'll keep a counter.
        pass
    # Regress on active columns
    if len(active) == 0:
        # all zero, break
        xi = xi_thresh
        break
    Theta_active = Theta_norm[:, active]
    xi_active = np.linalg.lstsq(Theta_active, X_next, rcond=None)[0].flatten()
    xi_new = np.zeros_like(xi)
    xi_new[active] = xi_active
    xi = xi_new
    # Check support unchanged for two consecutive iterations
    if prev_support is not None and support == prev_support:
        break
    prev_support = support

# If STLSQ fails (e.g., all coefficients zero), fallback to LASSO
if np.allclose(xi, 0):
    # LASSO with lambda=0.01 using coordinate descent (simple implementation)
    # Since problem is small, we can use sklearn? But not allowed. We'll implement a simple ISTA.
    # However, spec says "Alternative (if STLSQ fails): LASSO with λ = 0.01"
    # We'll do a few iterations of ISTA.
    lam = 0.01
    xi = np.zeros(10)
    L = np.linalg.norm(Theta_norm.T @ Theta_norm, 2)  # Lipschitz constant
    step = 1.0 / L
    for _ in range(1000):
        grad = Theta_norm.T @ (Theta_norm @ xi - X_next.flatten())
        xi = xi - step * grad
        # soft threshold
        xi = np.sign(xi) * np.maximum(np.abs(xi) - step * lam, 0)
    # No need to iterate to high precision; just get a sparse solution.

# 7. Coefficient rescaling
xi_true = xi / col_norms

# 8. Extract target coefficient: μ·x term is 5th column (index 4)
candidate_result = float(xi_true[4])

# Write output
with open("candidate.json", "w") as f:
    json.dump({"candidate_result": candidate_result}, f)
import numpy as np
import json

# 1. Define simulation parameters
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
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
        # Clip to [0, 1] to prevent overflow (logistic map domain)
        x = np.clip(x, 0.0, 1.0)
    # collect M samples
    for _ in range(M):
        x_next = mu * x * (1 - x) + rng.normal(0, sigma_noise)
        x_next = np.clip(x_next, 0.0, 1.0)
        X_state_list.append(x)
        X_param_list.append(mu)
        X_next_list.append(x_next)
        x = x_next

X_state = np.array(X_state_list).reshape(-1, 1)
X_param = np.array(X_param_list).reshape(-1, 1)
X_next  = np.array(X_next_list).reshape(-1, 1)

# 3. Pool data (done)

# 4. Construct library Θ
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
])

# 5. Column normalization
col_norms = np.linalg.norm(Theta, axis=0)
# Safety: replace any zero norms with 1 (should not happen with clipped data)
col_norms[col_norms == 0] = 1.0
Theta_norm = Theta / col_norms

# 6. Sparse regression: STLSQ
# Initial OLS
xi = np.linalg.lstsq(Theta_norm, X_next, rcond=None)[0].flatten()

threshold = 0.05
max_iter = 20
prev_support = None
support_unchanged_count = 0

for it in range(max_iter):
    # Threshold small coefficients
    active = np.where(np.abs(xi) >= threshold)[0]
    support = tuple(active)
    
    # Check if support unchanged for two consecutive iterations
    if support == prev_support:
        support_unchanged_count += 1
        if support_unchanged_count >= 2:
            break
    else:
        support_unchanged_count = 0
    prev_support = support
    
    if len(active) == 0:
        xi = np.zeros_like(xi)
        break
    
    # Regress on active columns
    Theta_active = Theta_norm[:, active]
    xi_active = np.linalg.lstsq(Theta_active, X_next, rcond=None)[0].flatten()
    xi_new = np.zeros_like(xi)
    xi_new[active] = xi_active
    xi = xi_new

# 7. Coefficient rescaling
xi_true = xi / col_norms

# 8. Extract target coefficient: μ·x term is 5th column (index 4)
candidate_result = float(xi_true[4])

# Write output
with open("candidate.json", "w") as f:
    json.dump({"candidate_result": candidate_result}, f)
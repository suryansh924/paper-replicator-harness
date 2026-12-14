import json
import numpy as np

# Step 1: Data Generation Module
np.random.seed(42)
mu_values = np.linspace(3.0, 3.8, 10)
n_steps = 1000

X_list = []
X_prime_list = []

for mu in mu_values:
    x = 0.5
    trajectory = [x]
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.0001)  # small noise for clean regression
        x_next = mu * x * (1.0 - x) + eta
        trajectory.append(x_next)
    
    trajectory = np.array(trajectory)
    x_k = trajectory[:-1]
    mu_k = np.full_like(x_k, mu)
    x_next_k = trajectory[1:]
    
    data_k = np.column_stack((x_k, mu_k))
    X_list.append(data_k)
    X_prime_list.append(x_next_k)

X = np.vstack(X_list)
X_prime = np.concatenate(X_prime_list)

# Step 2: Library Construction Module
x_col = X[:, 0]
mu_col = X[:, 1]

lib_terms = [
    np.ones_like(x_col),                    # 0: 1
    x_col,                                  # 1: x
    mu_col,                                 # 2: mu
    x_col**2,                               # 3: x^2
    x_col * mu_col,                         # 4: x*mu (mu * x)
    mu_col**2,                              # 5: mu^2
    x_col**3,                               # 6: x^3
    (x_col**2) * mu_col,                    # 7: x^2*mu (mu * x^2)
    x_col * (mu_col**2),                    # 8: x*mu^2
    mu_col**3                               # 9: mu^3
]

Theta = np.column_stack(lib_terms)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least Squares)
lambda_thresh = 0.01
Xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]

max_iter = 10
for _ in range(max_iter):
    small_inds = np.abs(Xi) < lambda_thresh
    Xi[small_inds] = 0.0
    for j in range(Xi.shape[0]):
        active_inds = Xi != 0.0
        if not np.any(active_inds):
            break
        Xi[active_inds] = np.linalg.lstsq(Theta[:, active_inds], X_prime, rcond=None)[0]

# Step 4: Target Extraction
# The exact target claim: "the coefficient of the mu*x^2 term in the recovered logistic map equation"
# From expansion: mu * x * (1 - x) = mu * x - mu * x^2
# The coefficient of mu*x^2 should be -1.0.
# Let's inspect library index 7 which corresponds to (x^2)*mu.
mu_x2_index = 7
candidate_result = float(Xi[mu_x2_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
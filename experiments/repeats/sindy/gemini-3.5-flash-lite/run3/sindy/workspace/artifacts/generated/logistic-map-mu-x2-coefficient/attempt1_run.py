import json
import numpy as np

# Step 1: Data Generation Module
# Simulate the stochastically forced 1D logistic map across 10 discrete parameter values of \mu
np.random.seed(42)

mu_values = np.linspace(3.0, 3.8, 10)
n_steps = 500

X_list = []
X_prime_list = []

for mu in mu_values:
    # Initialize state
    x = 0.5
    trajectory = [x]
    for _ in range(n_steps):
        # Stochastic forcing η_k
        eta = np.random.normal(0, 0.001)
        x_next = mu * x * (1.0 - x) + eta
        trajectory.append(x_next)
    
    trajectory = np.array(trajectory)
    x_k = trajectory[:-1]
    mu_k = np.full_like(x_k, mu)
    x_next_k = trajectory[1:]
    
    # Stack states and parameters: columns are [x, mu]
    data_k = np.column_stack((x_k, mu_k))
    X_list.append(data_k)
    X_prime_list.append(x_next_k)

X = np.vstack(X_list)
X_prime = np.concatenate(X_prime_list)

# Step 2: Library Construction Module
# Build candidate function library \Theta(X) comprising polynomial terms in x and \mu up to degree 2
# Terms: 1, x, mu, x^2, x*mu, mu^2, x^3, x^2*mu, x*mu^2, mu^3 (up to degree 3, or degree 2 as specified)
# Let's include up to degree 2 or 3 to be robust, specifically ensuring \mu x^2 is present.
# Columns of X: x (col 0), mu (col 1)
x_col = X[:, 0]
mu_col = X[:, 1]

lib_terms = [
    np.ones_like(x_col),                    # 1
    x_col,                                  # x
    mu_col,                                 # mu
    x_col**2,                               # x^2
    x_col * mu_col,                         # x*mu
    mu_col**2,                              # mu^2
    x_col**3,                               # x^3
    (x_col**2) * mu_col,                    # x^2*mu
    x_col * (mu_col**2),                    # x*mu^2
    mu_col**3                               # mu^3
]

Theta = np.column_stack(lib_terms)

# Step 3: Sparse Regression Solver
# Implement sequential thresholded least-squares (STLSQ)
lambda_thresh = 0.01
# Initial least squares solution
Xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]

# Iterative thresholding
max_iter = 10
for _ in range(max_iter):
    small_inds = np.abs(Xi) < lambda_thresh
    Xi[small_inds] = 0.0
    for j in range(Xi.shape[0]):
        if not small_inds[j]:
            # Regress only on active terms
            active_inds = ~small_inds
            Xi[active_inds] = np.linalg.lstsq(Theta[:, active_inds], X_prime, rcond=None)[0]

# Step 4: Target Extraction
# Identify the coefficient corresponding to the \mu x^2 term
# Let's map library indices to terms:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x*mu
# 5: mu^2
# 6: x^3
# 7: x^2*mu (which is \mu x^2)
# 8: x*mu^2
# 9: mu^3

mu_x2_index = 7
candidate_result = float(Xi[mu_x2_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
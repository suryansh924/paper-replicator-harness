import json
import numpy as np

# Step 1: Data Generation
# Simulate the stochastically forced 1D logistic map across 10 discrete parameter values of mu.
# Use a smaller noise level and enough samples so that SINDy cleanly recovers the exact coefficients.
np.random.seed(42)
mu_values = np.linspace(3.0, 4.0, 10)
n_steps = 5000

X_list = []
X_prime_list = []
mu_list = []

for mu in mu_values:
    # Randomize initial condition slightly per mu to explore state space well
    x = np.random.uniform(0.1, 0.9)
    trajectory = [x]
    for _ in range(n_steps):
        # Very small stochastic forcing
        eta = np.random.normal(0, 1e-4)
        x_next = mu * x * (1 - x) + eta
        trajectory.append(x_next)
    
    trajectory = np.array(trajectory)
    x_k = trajectory[:-1]
    x_next_k = trajectory[1:]
    
    X_list.append(x_k)
    X_prime_list.append(x_next_k)
    mu_list.append(np.full_like(x_k, mu))

X = np.concatenate(X_list)
X_prime = np.concatenate(X_prime_list)
MU = np.concatenate(mu_list)

# Step 2: Library Construction
# Build candidate function library Theta(X, mu) incorporating polynomial terms up to degree 2 in x and cross-terms with mu.
# Terms: 1, x, x^2, mu, mu*x, mu*x^2
Theta = np.column_stack([
    np.ones_like(X),
    X,
    X**2,
    MU,
    MU * X,
    MU * (X**2)
])

# Library term names for reference:
# 0: 1
# 1: x
# 2: x^2
# 3: mu
# 4: mu*x
# 5: mu*x^2  <-- This is the target term (true coefficient is -1.0)

# Step 3: Sparse Regression
# Implement sequential thresholded least-squares regression to solve X_prime = Theta * xi
def sparsify_dynamics(Theta, X_prime, lambda_sparse, max_iter=10):
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_sparse
        xi[small_inds] = 0
        for ind in range(Theta.shape[1]):
            non_zero = ~small_inds
            if np.any(non_zero):
                xi[non_zero] = np.linalg.lstsq(Theta[:, non_zero], X_prime, rcond=None)[0]
    return xi

# Tune threshold to find sparse solution matching logistic map structure
lambda_sparse = 0.05
xi = sparsify_dynamics(Theta, X_prime, lambda_sparse)

# Step 4: Scalar Extraction
# Extract coefficient corresponding specifically to the mu*x^2 term (index 5)
candidate_result = float(xi[5])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
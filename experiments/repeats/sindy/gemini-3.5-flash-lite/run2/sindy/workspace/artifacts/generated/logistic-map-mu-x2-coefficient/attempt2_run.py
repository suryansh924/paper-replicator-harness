import json
import numpy as np

# Step 1: Simulator and Data Generation
# To avoid overflow in the logistic map when mu > 4.0 or due to stochastic accumulation,
# keep mu within a stable range [2.5, 3.9] and use a smaller noise variance or clip values.
np.random.seed(42)

mu_values = np.linspace(2.5, 3.9, 10)
n_steps_per_mu = 500
x_init_count = 5

X_list = []
X_prime_list = []

for mu in mu_values:
    for _ in range(x_init_count):
        x = np.random.uniform(0.1, 0.9)
        for k in range(n_steps_per_mu):
            eta = np.random.normal(0, 1e-4)
            x_next = mu * x * (1.0 - x) + eta
            # Clip to prevent overflow/explosion in chaotic regimes
            x_next = np.clip(x_next, -10.0, 10.0)
            
            X_list.append([x, mu])
            X_prime_list.append([x_next, mu])
            
            x = x_next

X = np.array(X_list)
X_prime = np.array(X_prime_list)

# Step 2: Library Construction
def build_comprehensive_library(X_data):
    x = X_data[:, 0]
    mu = X_data[:, 1]
    
    lib = np.column_stack([
        np.ones_like(x),
        x,
        mu,
        x**2,
        x * mu,
        mu**2,
        mu * (x**2),
        mu**2 * x
    ])
    return lib

Theta_comp = build_comprehensive_library(X)

# Step 3: Sparse Regression Solver with regularization/stability checks
def sparsify_coefficients(Theta, X_prime_target, threshold=0.05, max_iter=10):
    # Add a small ridge penalty to lstsq to prevent singular matrix / SVD non-convergence
    # (Theta^T Theta + lambda I)^(-1) Theta^T b
    lam = 1e-8
    ATA = Theta.T @ Theta + lam * np.eye(Theta.shape[1])
    ATb = Theta.T @ X_prime_target
    Xi = np.linalg.solve(ATA, ATb)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0.0
        
        for ind in range(X_prime_target.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            SubTheta = Theta[:, big_inds]
            SubATA = SubTheta.T @ SubTheta + lam * np.eye(SubTheta.shape[1])
            SubATb = SubTheta.T @ X_prime_target[:, ind]
            Xi[big_inds, ind] = np.linalg.solve(SubATA, SubATb)
            Xi[~big_inds, ind] = 0.0
            
    return Xi

Xi_comp = sparsify_coefficients(Theta_comp, X_prime[:, 0:1], threshold=0.05)

# Step 4: Coefficient Extraction
# Columns of Theta_comp:
# 0: 1, 1: x, 2: mu, 3: x^2, 4: x*mu, 5: mu^2, 6: mu*x^2, 7: mu^2*x
mu_x2_index = 6
candidate_result = float(Xi_comp[mu_x2_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
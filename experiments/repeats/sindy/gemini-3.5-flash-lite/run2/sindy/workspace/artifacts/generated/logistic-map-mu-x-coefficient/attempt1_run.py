import json
import numpy as np

# Step 1: Simulate stochastically forced logistic map trajectories sampled at 10 discrete parameter values of \mu.
np.random.seed(42)
mu_values = np.linspace(3.5, 3.9, 10)
n_steps_per_mu = 1000
noise_std = 0.001

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    # Initial state
    x = 0.5
    trajectory = [x]
    for _ in range(n_steps_per_mu + 50):  # burn-in
        eta = np.random.normal(0, noise_std)
        x = mu * x * (1.0 - x) + eta
        # Keep x bounded just in case of divergence, though logistic map stays in [0,1] roughly
        x = max(0.0, min(1.0, x))
    
    # Collect training data after burn-in
    for _ in range(n_steps_per_mu):
        eta = np.random.normal(0, noise_std)
        x_next = mu * x * (1.0 - x) + eta
        X_list.append(x)
        X_next_list.append(x_next)
        Mu_list.append(mu)
        x = x_next

X = np.array(X_list)
X_next = np.array(X_next_list)
Mu = np.array(Mu_list)

# Step 2: Construct the data matrices X_states and X_prime across sampled parameter values
# Here state vector includes x and mu, but for the map update, 
# we regress x_{k+1} as a function of x_k and \mu_k.
# Let's stack features: [x, mu]
Data_states = np.vstack([X, Mu]).T  # shape (N, 2)
X_prime = X_next                     # shape (N,)

# Step 3: Build candidate library matrix Theta(X) containing polynomial functions of x and mu up to degree 2
# Terms: 1, x, mu, x^2, x*mu, mu^2
library_columns = [
    np.ones_like(X),
    X,
    Mu,
    X**2,
    X * Mu,
    Mu**2
]
feature_names = ['1', 'x', 'mu', 'x^2', 'x*mu', 'mu^2']
Theta = np.column_stack(library_columns)

# Step 4: Perform sparse regression (sequential thresholded least-squares) on X_prime = Theta * Xi
def sparsify_coefficients(Theta, X_prime, threshold=0.01, max_iter=10, lambda_reg=1e-5):
    # Initial least squares with ridge penalty for numerical stability
    w = np.linalg.solve(Theta.T @ Theta + lambda_reg * np.eye(Theta.shape[1]), Theta.T @ X_prime)
    for _ in range(max_iter):
        small_inds = np.abs(w) < threshold
        w[small_inds] = 0.0
        for ind in range(Theta.shape[1]):
            if not small_inds[ind]:
                # Re-solve least squares on non-zero indices
                active_inds = ~small_inds
                if not np.any(active_inds):
                    break
                Theta_sub = Theta[:, active_inds]
                w_sub = np.linalg.solve(Theta_sub.T @ Theta_sub + lambda_reg * np.eye(Theta_sub.shape[1]), Theta_sub.T @ X_prime)
                w = np.zeros(Theta.shape[1])
                w[active_inds] = w_sub
    return w

Xi = sparsify_coefficients(Theta, X_prime, threshold=0.05)

# Step 5: Extract and output the coefficient of the \mu x term
mu_x_index = feature_names.index('x*mu')
candidate_result = float(Xi[mu_x_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
import json
import numpy as np

# Step 1: Implement the logistic map simulator with stochastic forcing across 10 discrete values of mu
np.random.seed(42)

mu_values = np.linspace(2.5, 3.8, 10)  # Use slightly lower upper bound to avoid explosive chaos leading to overflow
n_steps = 1000
x_initial = 0.2
sigma_noise = 1e-4

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = np.zeros(n_steps)
    x[0] = x_initial
    eta = np.random.normal(0, sigma_noise, n_steps)
    for k in range(n_steps - 1):
        val = mu * x[k] * (1.0 - x[k]) + eta[k]
        # Clip to prevent overflow/inf
        if not np.isfinite(val) or abs(val) > 1e3:
            val = 1.0
        x[k+1] = val
    
    # Collect data for steps k to n_steps - 2, discarding transient
    for k in range(100, n_steps - 1):
        if np.isfinite(x[k]) and np.isfinite(x[k+1]):
            X_list.append(x[k])
            X_next_list.append(x[k+1])
            Mu_list.append(mu)

X_state = np.array(X_list)
Mu_state = np.array(Mu_list)
X_next = np.array(X_next_list)

# Step 2: Construct the library matrix Theta(X) comprising polynomial candidate functions up to degree 2
# States are x and mu. Terms: 1, x, mu, x^2, x*mu, mu^2
Theta = np.column_stack([
    np.ones_like(X_state),
    X_state,
    Mu_state,
    X_state**2,
    X_state * Mu_state,
    Mu_state**2
])

# Step 3: Set up the regression problem relating successor state x_{k+1} to Theta(X)
# X_next = Theta * Xi

# Step 4: Apply sparse regression (Sequential Thresholded Least Squares) to solve for Xi
def sparsify_dynamics(Theta, X_next, lambda_thresh=0.01, max_iter=10):
    # Handle any potential non-finite values safely
    Theta = np.nan_to_num(Theta, nan=0.0, posinf=1e5, neginf=-1e5)
    X_next = np.nan_to_num(X_next, nan=0.0, posinf=1e5, neginf=-1e5)
    
    xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_thresh
        xi[small_inds] = 0.0
        for ind in range(Theta.shape[1]):
            if not small_inds[ind]:
                ridge_idx = ~small_inds
                if np.sum(ridge_idx) > 0:
                    xi[ridge_idx] = np.linalg.lstsq(Theta[:, ridge_idx], X_next, rcond=None)[0]
    return xi

Xi = sparsify_dynamics(Theta, X_next, lambda_thresh=0.05, max_iter=10)

# Step 5: Extract and output the recovered coefficient corresponding to the mu*x term
# Library columns: [1, x, mu, x^2, x*mu, mu^2]
# Index 4 corresponds to x*mu (mu*x)
mu_x_coeff = float(Xi[4])

json.dump({"candidate_result": mu_x_coeff}, open("candidate.json", "w"))
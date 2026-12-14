import numpy as np
import json

# Step 1: Simulate or generate the 1D logistic map time-series data
# To avoid overflow (since mu is up to 4.0 and values can escape [0, 1] if unclipped or unstable, 
# though standard logistic map stays bounded if initialized properly, stochastic forcing can push it outside or explode if not kept in check).
# Also, use parameter range where the logistic map is well-behaved or clip values to valid domain [0, 1] 
# so that trajectories don't overflow to infinity.
np.random.seed(42)
mu_values = np.linspace(2.0, 3.8, 10)
n_steps = 500

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = np.random.uniform(0.2, 0.8)
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.0001)
        x_next = mu * x * (1.0 - x) + eta
        # Clip to prevent overflow/explosion in simulation
        x_next = np.clip(x_next, -10.0, 10.0)
        
        X_list.append(x)
        X_next_list.append(x_next)
        Mu_list.append(mu)
        
        x = x_next

X = np.array(X_list)
X_next = np.array(X_next_list)
Mu = np.array(Mu_list)

# Step 2: Construct the library matrix Θ(X, μ) containing polynomial candidate functions
Theta = np.column_stack([
    np.ones_like(X),
    X,
    Mu,
    X**2,
    Mu * X,
    Mu * (X**2),
    Mu**2,
    (Mu**2) * X,
    (Mu**2) * (X**2)
])

feature_names = ['1', 'x', 'mu', 'x^2', 'mu*x', 'mu*x^2', 'mu^2', 'mu^2*x', 'mu^2*x^2']

# Handle any potential NaNs or infs in Theta or X_next due to extreme values
valid_idx = np.isfinite(X_next) & np.all(np.isfinite(Theta), axis=1)
X_next = X_next[valid_idx]
Theta = Theta[valid_idx]

# Step 3: Solve the sparse regression problem X' = Θ(X, μ) Ξ using Sequential Thresholded Least-Squares (STLSQ)
def sparsify_dynamics(Theta, X_prime, max_iter=10, threshold=0.05):
    w = np.linalg.lstsq(Theta, X_prime, rcond=1e-5)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(w) < threshold
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
        w = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=1e-5)[0]
        # Map back to full size
        w_full = np.zeros(Theta.shape[1])
        w_full[big_inds] = w
        w = w_full
            
    return w

Xi = sparsify_dynamics(Theta, X_next, max_iter=10, threshold=0.05)

# Step 4: Extract and output the coefficient corresponding specifically to the μ x term
mu_x_idx = feature_names.index('mu*x')
candidate_result = float(Xi[mu_x_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
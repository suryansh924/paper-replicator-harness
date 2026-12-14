import numpy as np
import json

# Step 1: Simulate or generate the 1D logistic map time-series data
np.random.seed(42)
mu_values = np.linspace(2.5, 4.0, 10)
n_steps = 1000

X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = np.random.uniform(0.1, 0.9)
    for _ in range(n_steps):
        # Stochastic forcing η_k
        eta = np.random.normal(0, 0.001)
        x_next = mu * x * (1.0 - x) + eta
        
        X_list.append(x)
        X_next_list.append(x_next)
        Mu_list.append(mu)
        
        x = x_next

X = np.array(X_list)
X_next = np.array(X_next_list)
Mu = np.array(Mu_list)

# Step 2: Construct the library matrix Θ(X, μ) containing polynomial candidate functions
# Features: 1, x, mu, x^2, mu*x, mu*x^2, mu^2, mu^2*x, mu^2*x^2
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

# Step 3: Solve the sparse regression problem X' = Θ(X, μ) Ξ using Sequential Thresholded Least-Squares (STLSQ)
def sparsify_dynamics(Theta, X_prime, lambda_val, max_iter=10, threshold=0.1):
    # Initial least-squares fit
    w = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(w) < threshold
        w[small_inds] = 0
        
        for ind in range(w.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            w[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_prime[:, ind], rcond=None)[0]
            w[~big_inds, ind] = 0
            
    return w

Xi = sparsify_dynamics(Theta, X_next, lambda_val=0.01, threshold=0.05)

# Step 4: Extract and output the coefficient corresponding specifically to the μ x term
mu_x_idx = feature_names.index('mu*x')
candidate_result = float(Xi[mu_x_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
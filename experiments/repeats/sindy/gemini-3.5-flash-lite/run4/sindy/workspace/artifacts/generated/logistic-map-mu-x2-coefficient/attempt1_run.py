import json
import numpy as np

# Step 1: Implement the 1D logistic map simulator with stochastic forcing
# across 10 discrete parameter values of mu to generate training state trajectories.
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps = 1000
X_list = []
X_next_list = []

for mu in mu_values:
    x = 0.5 * np.ones(100)  # multiple initial conditions or one long trajectory
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.001, size=x.shape)
        x_next = mu * x * (1 - x) + eta
        # Store pairs
        X_list.append(np.column_stack([np.ones_like(x), x, mu, mu * x, x**2, mu * (x**2)])) # Wait, build library in Step 2.
        # Just store raw states for Step 2
        # Actually, let's keep data generation pure:
        pass

# Re-doing clean step-by-step per instructions
# Step 1: Data Generation
X_all = []
X_next_all = []

for mu in mu_values:
    # Generate a trajectory
    x = 0.2
    traj = []
    for k in range(500):
        eta = np.random.normal(0, 0.0001)
        x_next = mu * x * (1.0 - x) + eta
        traj.append((x, x_next, mu))
        x = x_next
    
    for t in traj:
        X_all.append([t[0], t[2]]) # state x, parameter mu
        X_next_all.append(t[1])

X_all = np.array(X_all)
X_next_all = np.array(X_next_all)

# Step 2: Construct the candidate library matrix Theta(X) incorporating polynomial combinations of state x and parameter mu.
# We want to capture x_{k+1} = mu * x - mu * x^2 (+ noise)
# Let's build a polynomial library up to degree 2 in x and including mu interactions.
# Features: [1, x, mu, x^2, mu*x, mu*(x^2)]
x_col = X_all[:, 0]
mu_col = X_all[:, 1]

Theta = np.column_stack([
    np.ones_like(x_col),
    x_col,
    mu_col,
    x_col**2,
    mu_col * x_col,
    mu_col * (x_col**2)
])

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_next, lambda_thresh=0.01, max_iter=10):
    # Initial least-squares fit
    xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_thresh
        xi[small_inds] = 0.0
        for ind in range(Theta.shape[1]):
            if not small_inds[ind]:
                # Regress only on non-zero columns
                not_small = ~small_inds
                xi_sub = np.linalg.lstsq(Theta[:, not_small], X_next, rcond=None)[0]
                xi = np.zeros(Theta.shape[1])
                xi[not_small] = xi_sub
    return xi

Xi = sparsify_dynamics(Theta, X_next_all, lambda_thresh=0.005)

# Step 4: Extract and output the coefficient of the mu*x^2 term from the identified coefficient vector
# Library columns:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu*x
# 5: mu*x^2
coeff_mu_x2 = float(Xi[5])

json.dump({"candidate_result": coeff_mu_x2}, open("candidate.json", "w"))
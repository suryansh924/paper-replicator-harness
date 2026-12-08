import numpy as np
import json

# Step 1: Implement the stochastic logistic map simulator
# Taking state x_k and parameter mu with stochastic forcing eta_k to generate 
# training trajectories across 10 discrete mu values.
np.random.seed(42)

# Generate 10 discrete mu values in a range where dynamics are interesting/stable/chaotic (e.g., [3.5, 4.0])
mu_values = np.linspace(3.6, 3.9, 10)

n_steps_per_mu = 2000
noise_std = 1e-6

X_list = []
X_next_list = []
MU_list = []

for mu in mu_values:
    # Initialize state
    x = 0.4
    trajectory = [x]
    for k in range(n_steps_per_mu):
        eta_k = np.random.normal(0, noise_std)
        x_next = mu * x * (1.0 - x) + eta_k
        trajectory.append(x_next)
    
    trajectory = np.array(trajectory)
    x_k = trajectory[:-1]
    x_next_k = trajectory[1:]
    
    X_list.append(x_k)
    X_next_list.append(x_next_k)
    MU_list.append(np.full_like(x_k, mu))

X_all = np.concatenate(X_list)
X_next_all = np.concatenate(X_next_list)
MU_all = np.concatenate(MU_list)


# Step 2: Construct the candidate function library generator Theta(X, mu)
# combining polynomial terms of x and the bifurcation parameter mu.
def build_library(x, mu, max_deg_x=3, max_deg_mu=1):
    library_columns = []
    library_names = []
    
    for d_mu in range(max_deg_mu + 1):
        for d_x in range(max_deg_x + 1):
            col = (mu ** d_mu) * (x ** d_x)
            library_columns.append(col)
            library_names.append(f"mu^{d_mu} * x^{d_x}")
            
    Theta = np.column_stack(library_columns)
    return Theta, library_names

Theta, lib_names = build_library(X_all, MU_all, max_deg_x=3, max_deg_mu=1)


# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_next, lambda_thresh=1e-3, max_iter=15):
    Xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    n_features = Theta.shape[1]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_thresh
        Xi[small_inds] = 0.0
        
        active_inds = ~small_inds
        if np.sum(active_inds) == 0:
            break
            
        Xi_active = np.linalg.lstsq(Theta[:, active_inds], X_next, rcond=None)[0]
        Xi = np.zeros(n_features)
        Xi[active_inds] = Xi_active
        
    return Xi

Xi_recovered = sparsify_dynamics(Theta, X_next_all, lambda_thresh=1e-3)


# Step 4: Execute identification and compute relative error percentage
mu_x_idx = lib_names.index("mu^1 * x^1")
mu_x2_idx = lib_names.index("mu^1 * x^2")

true_mu_x = 1.0
true_mu_x2 = -1.0

recovered_mu_x = Xi_recovered[mu_x_idx]
recovered_mu_x2 = Xi_recovered[mu_x2_idx]

error_mu_x = abs(recovered_mu_x - true_mu_x) / abs(true_mu_x)
error_mu_x2 = abs(recovered_mu_x2 - true_mu_x2) / abs(true_mu_x2)

max_rel_error = max(error_mu_x, error_mu_x2)
candidate_result = float(max_rel_error * 100.0)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
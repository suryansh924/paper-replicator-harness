import json
import numpy as np

# Step 1: Simulate time-series measurements of the stochastically forced 1D logistic map
# across multiple discrete parameter values of \mu.
np.random.seed(42)

# 10 discrete parameter values of \mu in a stable range for the logistic map, e.g., [3.0, 3.8]
mu_values = np.linspace(3.0, 3.8, 10)
n_steps_per_mu = 1000

X_list = []
Mu_list = []
X_next_list = []

for mu in mu_values:
    # Initialize state in a valid range
    x = 0.4
    for _ in range(100):  # transient burn-in
        x = mu * x * (1.0 - x)
        
    trajectory = [x]
    for _ in range(n_steps_per_mu):
        eta_k = np.random.normal(0, 1e-4) # small stochastic forcing
        x_next = mu * x * (1.0 - x) + eta_k
        # Clip to prevent overflow if dynamics wander outside bounds temporarily
        x_next = np.clip(x_next, -1e3, 1e3)
        trajectory.append(x_next)
        x = x_next
        
    # Build data matrices
    traj = np.array(trajectory)
    x_curr = traj[:-1]
    x_next = traj[1:]
    
    # Filter out any non-finite values if they occurred
    valid = np.isfinite(x_curr) & np.isfinite(x_next)
    
    X_list.append(x_curr[valid])
    Mu_list.append(np.full_like(x_curr[valid], mu))
    X_next_list.append(x_next[valid])

X_data = np.concatenate(X_list)
Mu_data = np.concatenate(Mu_list)
Y_data = np.concatenate(X_next_list)

# Step 2: Construct the library matrix \Theta incorporating candidate polynomial functions
# of x and \mu up to the required degree (specifically including \mu x^2).
def build_library(x, mu):
    library_columns = [
        np.ones_like(x),
        x,
        mu,
        x**2,
        mu * x,
        mu * (x**2),
        x**3,
        mu * (x**3)
    ]
    return np.column_stack(library_columns)

Theta = build_library(X_data, Mu_data)

# Step 3: Perform sparse regression (sequential thresholded least-squares) to solve for \Xi
def sparsify_least_squares(Theta, Y, threshold=0.01, max_iter=10):
    # Initial least squares estimate using robust pseudo-inverse or lstsq with rcond
    xi, _, _, _ = np.linalg.lstsq(Theta, Y, rcond=1e-5)
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < threshold
        xi[small_inds] = 0.0
        
        active_inds = ~small_inds
        if not np.any(active_inds):
            break
            
        xi_active, _, _, _ = np.linalg.lstsq(Theta[:, active_inds], Y, rcond=1e-5)
        xi = np.zeros_like(xi)
        xi[active_inds] = xi_active
                
    return xi

Xi = sparsify_least_squares(Theta, Y_data, threshold=0.01)

# Step 4: Extract and write out the recovered scalar coefficient corresponding to the \mu x^2 term.
# Library order:
# 0: 1
# 1: x
# 2: \mu
# 3: x^2
# 4: \mu x
# 5: \mu x^2  <-- This is index 5
# 6: x^3
# 7: \mu x^3

target_coef = float(Xi[5])

json.dump({"candidate_result": target_coef}, open("candidate.json", "w"))
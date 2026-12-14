import json
import numpy as np

# Step 1: Implement the stochastic logistic map simulation
# 10 discrete parameter values of mu, e.g., evenly spaced between 3.5 and 4.0
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps_per_mu = 500
x0_list = np.linspace(0.1, 0.9, 20)  # multiple initial conditions per mu

X_list = []
X_prime_list = []

for mu in mu_values:
    for x0 in x0_list:
        x = x0
        trajectory = [x]
        for _ in range(n_steps_per_mu):
            eta_k = np.random.normal(0, 0.001)  # small stochastic forcing
            x_next = mu * x * (1.0 - x) + eta_k
            trajectory.append(x_next)
        
        # Collect pairs of (x_k, mu) -> x_{k+1}
        # To include mu in the regression, we can treat mu as part of the state or as an augmented feature.
        traj = np.array(trajectory)
        for k in range(len(traj) - 1):
            xk = traj[k]
            x_next = traj[k+1]
            X_list.append([xk, mu])
            X_prime_list.append(x_next)

X = np.array(X_list)          # columns: [x, mu]
X_prime = np.array(X_prime_list)  # target: x_next

# Step 2: Construct the library matrix Theta(X) containing polynomial candidate functions of x_k and mu
# Candidate functions up to appropriate degree (e.g., constant, x, mu, x^2, x*mu, mu^2, x^2*mu, etc.)
x_col = X[:, 0:1]
mu_col = X[:, 1:2]

def build_library(x, mu):
    ones = np.ones_like(x)
    lib = [
        ones,
        x,
        mu,
        x**2,
        x * mu,
        mu**2,
        x**3,
        (x**2) * mu,
        x * (mu**2),
        mu**3
    ]
    return np.hstack(lib)

Theta = build_library(x_col, mu_col)

# Step 3: Set up the sparse regression framework (sequential thresholded least squares)
def sparsify_dynamics(Theta, X_prime, lambda_val):
    # Initial least-squares fit
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    
    # Iterative thresholding
    n_features = Theta.shape[1]
    for _ in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(n_features):
            if not small_inds[ind]:
                # Re-fit on active coefficients
                active = ~small_inds
                xi[active] = np.linalg.lstsq(Theta[:, active], X_prime, rcond=None)[0]
    return xi

# Step 4: Execute the sparse regression on the simulated data matrices to extract the coefficient vector Xi
lambda_val = 0.01
Xi = sparsify_dynamics(Theta, X_prime, lambda_val)

# Step 5: Extract and output the coefficient of the mu*x^2 term
# Let's verify the library indexing:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x*mu
# 5: mu^2
# 6: x^3
# 7: x^2*mu  <-- This corresponds to the mu * x^2 term in the expanded equation: x_{k+1} = mu x - mu x^2 + eta_k
# Wait, the target claims: "coefficient of the mu*x^2 term". 
# In equation: x_{k+1} = \mu x_k - \mu x_k^2 + eta_k, the term is -\mu x_k^2, so the coefficient of mu*x^2 is -1.0.
# Let's inspect index 7 (which is (x^2)*mu).

candidate_result = float(Xi[7])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
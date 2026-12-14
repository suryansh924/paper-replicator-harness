import numpy as np
import json

# Step 1: Simulate the 1D logistic map with stochastic forcing across discrete parameter values mu
np.random.seed(42)
mu_values = np.linspace(2.5, 4.0, 50)
n_steps = 200
x_initial = 0.5

X_list = []
X_prime_list = []
mu_list = []

for mu in mu_values:
    x = x_initial
    for k in range(n_steps):
        eta = np.random.normal(0, 0.001)
        x_next = mu * x * (1.0 - x) + eta
        
        X_list.append(x)
        X_prime_list.append(x_next)
        mu_list.append(mu)
        
        x = x_next

# Step 2: Construct the data matrices X and X'
X_state = np.array(X_list)
X_prime = np.array(X_prime_list)
mu_arr = np.array(mu_list)

# Step 3: Build the candidate library matrix Theta(X, mu) incorporating polynomial functions of x and mu up to degree 2
# Terms: 1, x, mu, x^2, x*mu, mu^2, x^3, x^2*mu, x*mu^2, mu^3, etc.
# Let's include polynomials up to degree 3 in x and mu
def build_library(x, mu, max_deg=3):
    features = []
    names = []
    for d_mu in range(max_deg + 1):
        for d_x in range(max_deg + 1 - d_mu):
            features.append((mu**d_mu) * (x**d_x))
    return np.column_stack(features)

Theta = build_library(X_state, mu_arr, max_deg=3)

# Step 4: Implement sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_prime, lambda_threshold):
    # Initial least-squares fit
    Xi = np.linalg.pinv(Theta).dot(X_prime)
    n_terms = Theta.shape[1]
    
    for iteration in range(10):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        for ind in range(n_terms):
            if not small_inds[ind]:
                # Regress using only non-zero terms
                big_inds = ~small_inds
                Xi[big_inds] = np.linalg.pinv(Theta[:, big_inds]).dot(X_prime)
                Xi[~big_inds] = 0
    return Xi

# We need to identify which column corresponds to mu * x^2
# Let's inspect the library feature powers:
# d_mu ranges from 0 to 3, d_x ranges from 0 to 3 - d_mu
# mu * x^2 corresponds to d_mu = 1, d_x = 2
feature_index = None
idx = 0
for d_mu in range(4):
    for d_x in range(4 - d_mu):
        if d_mu == 1 and d_x == 2:
            feature_index = idx
        idx += 1

# Step 5: Execute identification pipeline
lambda_threshold = 0.05
Xi = sparsify_dynamics(Theta, X_prime, lambda_threshold)

coeff_mu_x2 = float(Xi[feature_index])

json.dump({"candidate_result": coeff_mu_x2}, open("candidate.json", "w"))
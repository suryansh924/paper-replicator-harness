import json
import numpy as np

# Step 1: Simulator and Data Generation
np.random.seed(42)

mu_values = np.linspace(2.5, 4.0, 10)
n_steps_per_mu = 1000
x_init_count = 5

X_list = []
X_prime_list = []

for mu in mu_values:
    for _ in range(x_init_count):
        x = np.random.uniform(0.1, 0.9)
        for k in range(n_steps_per_mu):
            # Stochastic forcing η_k with small variance
            eta = np.random.normal(0, 0.001)
            x_next = mu * x * (1.0 - x) + eta
            
            # State vector is [x, mu]
            # Next-state for x is x_next, next-state for mu is mu (since mu_{k+1} = mu_k)
            X_list.append([x, mu])
            X_prime_list.append([x_next, mu])
            
            x = x_next

X = np.array(X_list)
X_prime = np.array(X_prime_list)

# Step 2: Library Construction
# Candidate library containing polynomial terms up to degree 2 in x and mu
# Columns: [1, x, mu, x^2, x*mu, mu^2]
def build_library(X_data):
    x = X_data[:, 0]
    mu = X_data[:, 1]
    
    lib = np.column_stack([
        np.ones_like(x),
        x,
        mu,
        x**2,
        x * mu,
        mu**2
    ])
    return lib

Theta = build_library(X)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares)
def sparsify_coefficients(Theta, X_prime_target, threshold=0.1, max_iter=10):
    # Solve initial least squares: Theta * Xi = X_prime_target
    Xi, residuals, rank, s = np.linalg.lstsq(Theta, X_prime_target, rcond=None)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0.0
        
        for ind in range(X_prime_target.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind], _, _, _ = np.linalg.lstsq(
                Theta[:, big_inds], X_prime_target[:, ind], rcond=None
            )
            Xi[~big_inds, ind] = 0.0
            
    return Xi

# We solve for the first equation (governing x_{k+1})
# Target is X_prime[:, 0] corresponding to x_{k+1}
Xi = sparsify_coefficients(Theta, X_prime[:, 0:1], threshold=0.05)

# Step 4: Coefficient Extraction
# Library terms order: [1, x, mu, x^2, x*mu, mu^2]
# The equation is x_{k+1} = mu*x - mu*x^2 + ...
# We want the coefficient of the mu*x^2 term.
# Wait, let's look at the library columns carefully:
# Index 0: 1
# Index 1: x
# Index 2: mu
# Index 3: x^2
# Index 4: x*mu (which is mu*x)
# Index 5: mu^2
# The logistic map is mu*x*(1-x) = mu*x - mu*x^2.
# Therefore, the term is -mu*x^2, which corresponds to the 'x*mu' or 'mu*x^2' depending on library definition.
# Let's check if the spec mentions "mu*x^2 term". 
# The true equation expanded is: mu*x - mu*x^2. 
# Thus the coefficient of mu*x^2 (or x*mu, depending on how it's written) in the expansion 
# mu*x - mu*x^2 has -1 attached to the mu*x^2 term if explicitly included, or let's verify if mu*x^2 is a separate library feature.
# Let's expand the library to explicitly include mu*x^2 if needed, or check which column represents mu*x^2.
# Let's rebuild the library to explicitly include terms like mu*x^2:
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
Xi_comp = sparsify_coefficients(Theta_comp, X_prime[:, 0:1], threshold=0.05)

# Columns of Theta_comp:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x*mu
# 5: mu^2
# 6: mu*x^2
# 7: mu^2*x

mu_x2_index = 6
candidate_result = float(Xi_comp[mu_x2_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
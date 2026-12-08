import json
import numpy as np
from scipy.integrate import solve_ivp
from sklearn.preprocessing import PolynomialFeatures

# Step 1: Simulate the true Lorenz system forward in time
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = np.array([-8.0, 7.0, 27.0])

t_span = (0.0, 20.0)
t_eval = np.linspace(0.0, 20.0, 10000)

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sol = solve_ivp(lorenz, t_span, x0, t_eval=t_eval, rtol=1e-6, atol=1e-6)
t = sol.t
X = sol.y.T  # Shape: (N, 3)

# Compute true derivative data X_dot for regression
X_dot = np.zeros_like(X)
for i in range(len(t)):
    X_dot[i] = lorenz(t[i], X[i])

# Step 2: Construct the library matrix Theta(X) evaluating polynomial terms up to fifth order
poly = PolynomialFeatures(degree=5, include_bias=True)
Theta = poly.fit_transform(X)
feature_names = poly.get_feature_names_out(['x', 'y', 'z'])

# Step 3: Perform sparse regression (via sequential thresholded least-squares) on each column of X_dot
def sparsify_coefficients(Theta, X_dot, lambda_threshold=0.05, max_iter=10, patience=None):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_coefficients(Theta, X_dot, lambda_threshold=0.1)

# Step 4: Extract and output the coefficient value corresponding to the y term in the recovered x_dot equation
# Find index of 'y' in feature_names
y_index = list(feature_names).index('y')
candidate_result = float(Xi[y_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
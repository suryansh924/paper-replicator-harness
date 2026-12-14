import json
import numpy as np

# Step 1: Load data.csv to extract the state matrix X and derivative matrix X_dot
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
# X corresponds to x, y, z (columns 1, 2, 3)
# X_dot corresponds to dx, dy, dz (columns 4, 5, 6)
X = data[:, 1:4]
X_dot = data[:, 4:7]

# Step 2: Build the candidate library matrix Theta(X) up to fifth-order polynomials
# Columns of X are x, y, z
m, n = X.shape
x = X[:, 0]
y = X[:, 1]
z = X[:, 2]

library_functions = [lambda x, y, z: np.ones_like(x)]  # Constant term

# Linear terms
library_functions.extend([lambda x, y, z: x, lambda x, y, z: y, lambda x, y, z: z])

# Quadratic terms
library_functions.extend([
    lambda x, y, z: x**2, lambda x, y, z: x*y, lambda x, y, z: x*z,
    lambda x, y, z: y**2, lambda x, y, z: y*z, lambda x, y, z: z**2
])

# Cubic terms
library_functions.extend([
    lambda x, y, z: x**3, lambda x, y, z: x**2*y, lambda x, y, z: x**2*z,
    lambda x, y, z: x*y**2, lambda x, y, z: x*y*z, lambda x, y, z: x*z**2,
    lambda x, y, z: y**3, lambda x, y, z: y**2*z, lambda x, y, z: y*z**2,
    lambda x, y, z: z**3
])

# Quartic terms
library_functions.extend([
    lambda x, y, z: x**4, lambda x, y, z: x**3*y, lambda x, y, z: x**3*z,
    lambda x, y, z: x**2*y**2, lambda x, y, z: x**2*y*z, lambda x, y, z: x**2*z**2,
    lambda x, y, z: x*y**3, lambda x, y, z: x*y**2*z, lambda x, y, z: x*y*z**2,
    lambda x, y, z: x*z**3, lambda x, y, z: y**4, lambda x, y, z: y**3*z,
    lambda x, y, z: y**2*z**2, lambda x, y, z: y*z**3, lambda x, y, z: z**4
])

# Quintic terms
library_functions.extend([
    lambda x, y, z: x**5, lambda x, y, z: x**4*y, lambda x, y, z: x**4*z,
    lambda x, y, z: x**3*y**2, lambda x, y, z: x**3*y*z, lambda x, y, z: x**3*z**2,
    lambda x, y, z: x**2*y**3, lambda x, y, z: x**2*y**2*z, lambda x, y, z: x**2*y*z**2,
    lambda x, y, z: x**2*z**3, lambda x, y, z: x*y**4, lambda x, y, z: x*y**3*z,
    lambda x, y, z: x*y**2*z**2, lambda x, y, z: x*y*z**3, lambda x, y, z: x*z**4,
    lambda x, y, z: y**5, lambda x, y, z: y**4*z, lambda x, y, z: y**3*z**2,
    lambda x, y, z: y**2*z**3, lambda x, y, z: y*z**4, lambda x, y, z: z**5
])

Theta = np.column_stack([func(x, y, z) for func in library_functions])

# Step 3: Implement sparse regression optimization (sequential thresholded least-squares)
# Solve Theta * Xi = X_dot
lambda_reg = 0.05  # thresholding parameter
max_iter = 10
xi = np.linalg.pinv(Theta).dot(X_dot)

for _ in range(max_iter):
    small_inds = np.abs(xi) < lambda_reg
    xi[small_inds] = 0.0
    for ind in range(X_dot.shape[1]):
        big_inds = ~small_inds[:, ind]
        if np.any(big_inds):
            xi[big_inds, ind], _, _, _ = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)
            xi[~big_inds, ind] = 0.0

# Step 4: Extract the coefficient corresponding to the x term in the first row equation (dx)
# The library order is: 1 (const), x, y, z, ...
# So the coefficient of x in the first equation is xi[1, 0]
candidate_result = float(xi[1, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))
import numpy as np
import json

# Step 1: Load data
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
t = data[:, 0]
x = data[:, 1]
y = data[:, 2]
z = data[:, 3]
dx = data[:, 4]
dy = data[:, 5]
dz = data[:, 6]

m = len(t)
X = np.column_stack((x, y, z))  # m x 3
xdot = dx  # target for dx/dt

# Step 2: Construct library Θ (m x 56)
# Generate all exponent tuples (a,b,c) with a+b+c <= 5
exponents = []
for total_deg in range(6):  # 0 to 5
    for a in range(total_deg, -1, -1):
        for b in range(total_deg - a, -1, -1):
            c = total_deg - a - b
            exponents.append((a, b, c))
# exponents length should be 56
assert len(exponents) == 56

# Build Θ
Theta = np.ones((m, 56))
for idx, (a, b, c) in enumerate(exponents):
    if idx == 0:
        continue  # constant term already ones
    Theta[:, idx] = (x ** a) * (y ** b) * (z ** c)

# Step 3: Normalize columns
norms = np.linalg.norm(Theta, axis=0)
Theta_norm = Theta / norms

# Step 4: Target vector
y_target = xdot

# Step 5: Initial OLS using normal equations
# ξ = (Θ_norm^T Θ_norm)^{-1} Θ_norm^T y
A = Theta_norm.T @ Theta_norm
b = Theta_norm.T @ y_target
xi = np.linalg.solve(A, b)

# Step 6: STLSQ thresholding loop
lam = 0.1
max_iter = 20
for it in range(max_iter):
    small = np.abs(xi) < lam
    if not np.any(small):
        break
    xi[small] = 0.0
    active = ~small
    if np.sum(active) == 0:
        break
    # Re-solve on active columns using normal equations
    Theta_active = Theta_norm[:, active]
    A_active = Theta_active.T @ Theta_active
    b_active = Theta_active.T @ y_target
    xi_active = np.linalg.solve(A_active, b_active)
    xi[active] = xi_active

# Step 7: Rescale coefficients
xi_final = xi / norms

# Step 8: Extract coefficient of x (index 1)
candidate_result = float(xi_final[1])

# Write output
with open('candidate.json', 'w') as f:
    json.dump({"candidate_result": candidate_result}, f)
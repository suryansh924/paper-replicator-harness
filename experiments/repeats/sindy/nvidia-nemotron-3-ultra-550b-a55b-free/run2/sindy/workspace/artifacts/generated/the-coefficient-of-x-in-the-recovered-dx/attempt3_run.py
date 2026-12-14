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
# Order: lexicographic by total degree, then by variable order x, y, z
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

# Step 5: Initial OLS fit using least squares (more stable than normal equations)
xi, _, _, _ = np.linalg.lstsq(Theta_norm, y_target, rcond=None)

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
    # Re-solve least squares on active columns
    Theta_active = Theta_norm[:, active]
    xi_active, _, _, _ = np.linalg.lstsq(Theta_active, y_target, rcond=None)
    xi[active] = xi_active

# Step 7: Rescale coefficients to original library scaling
xi_final = xi / norms

# Step 8: Extract coefficient of x (index 1, second column after constant)
candidate_result = float(xi_final[1])

# Write output
with open('candidate.json', 'w') as f:
    json.dump({"candidate_result": candidate_result}, f)
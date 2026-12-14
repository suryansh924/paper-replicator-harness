import numpy as np
import json

# Step 1: Load and parse data.csv
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
t = data[:, 0]
x = data[:, 1]
y = data[:, 2]
z = data[:, 3]
dx = data[:, 4]
dy = data[:, 5]
dz = data[:, 6]

m = len(t)
X = np.column_stack((x, y, z))
Xdot = np.column_stack((dx, dy, dz))

# Step 2: Build polynomial library Θ(X) up to 5th order
# We need all monomials in (x, y, z) of total degree 0 through 5, ordered lexicographically by total degree then by x exponent, y exponent, z exponent.
# We'll generate the list of exponent tuples (i, j, k) for i+j+k <= 5, sorted by total degree, then i, then j, then k.
exponents = []
for total_deg in range(0, 6):
    for i in range(total_deg + 1):
        for j in range(total_deg - i + 1):
            k = total_deg - i - j
            exponents.append((i, j, k))

# Verify we have 56 columns
assert len(exponents) == 56

# Build Theta matrix (m x 56)
Theta = np.ones((m, 56))
for col_idx, (i, j, k) in enumerate(exponents):
    if i == 0 and j == 0 and k == 0:
        Theta[:, col_idx] = 1.0
    else:
        Theta[:, col_idx] = (x ** i) * (y ** j) * (z ** k)

# The column for y is the 3rd column (0-indexed 2) because degree 0: 1 (index 0), degree 1: x (1), y (2), z (3)
y_col_idx = 2
# Sanity check: exponents[2] should be (0,1,0)
assert exponents[y_col_idx] == (0, 1, 0)

# Step 3: Normalize library columns
norms = np.linalg.norm(Theta, axis=0)
# Avoid division by zero (should not happen)
norms[norms == 0] = 1.0
Theta_norm = Theta / norms

# Step 4: Run STLSQ on the first row (dx/dt)
b = dx  # target vector for dx/dt
# Use Theta_norm for regression
A = Theta_norm
# Initial least squares
xi = np.linalg.lstsq(A, b, rcond=None)[0]

lam = 0.1
max_iter = 20
for it in range(max_iter):
    small = np.abs(xi) < lam
    if np.all(small == (np.abs(xi) < lam)):  # no change in support? Actually we need to check if support changed from previous iteration
        # We'll track support change
        pass
    # Set small coefficients to zero
    xi[small] = 0
    # Identify active columns
    active = ~small
    if np.sum(active) == 0:
        break
    # Re-solve least squares on active columns
    xi_active = np.linalg.lstsq(A[:, active], b, rcond=None)[0]
    xi_new = np.zeros_like(xi)
    xi_new[active] = xi_active
    # Check for convergence (support unchanged)
    if np.array_equal(active, np.abs(xi) >= lam):
        xi = xi_new
        break
    xi = xi_new

# Step 5: Rescale coefficients if normalization was used
xi_final = xi / norms

# Step 6: Extract the coefficient at the index corresponding to monomial y
candidate_result = float(xi_final[y_col_idx])

# Write output
with open("candidate.json", "w") as f:
    json.dump({"candidate_result": candidate_result}, f)